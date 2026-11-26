#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Measure the cost of a shared supervisor at a given sandbox count.
#
# Deploys the Helm chart into a fresh namespace on a kind cluster created with
# the Podman provider, overlays the shared supervisor pool limit so N sandboxes
# fit, creates N idle sandboxes, and reads the supervisor's cost out of band: a
# `kubectl debug --target=supervisor` container shares the supervisor's
# process namespace and reads `/proc/1` directly, so the census needs no code
# inside the supervisor process. Results are JSON under
# `~/.cache/openshell/census/` (never `/tmp`, which is tmpfs on many hosts).
#
# Usage:
#   tasks/scripts/supervisor-cost-census.sh [--sandboxes N] [--keep-cluster]
#
# Environment:
#   OPENSHELL_CENSUS_SANDBOXES              Sandboxes to create (default 8).
#   OPENSHELL_CENSUS_SETTLE_SECONDS         Fixed wait before sampling (default 30).
#   OPENSHELL_CENSUS_SAMPLE_INTERVAL_SECONDS
#                                           Pause between samples (default 5).
#   OPENSHELL_CENSUS_MAX_SAMPLES            Stop after this many samples even if
#                                           the thread count never settles (default 6).
#   OPENSHELL_CENSUS_DEBUG_IMAGE            Image for the debug container
#                                           (default digest-pinned busybox 1.36;
#                                           the container runs with CAP_SYS_PTRACE
#                                           in the supervisor's process namespace,
#                                           so it runs known content).
#   OPENSHELL_CENSUS_SANDBOX_IMAGE          Passed to `sandbox create --from`.
#   OPENSHELL_CENSUS_CLUSTER                kind cluster name (default openshell-census).
#   OPENSHELL_CENSUS_KEEP_CLUSTER           Keep the kind cluster after the run.
#   OPENSHELL_CENSUS_RESULTS_DIR            Results directory.
#   OPENSHELL_E2E_KUBE_CONTEXT              Reuse this kubectl context instead of
#                                           creating a kind cluster.
#   OPENSHELL_E2E_KUBE_BUILD_IMAGES         Build the gateway, supervisor, and
#                                           sandbox images from this checkout
#                                           (default 1). With 0, the chart pulls
#                                           OPENSHELL_REGISTRY (default
#                                           ghcr.io/ai-openshell/openshell) at
#                                           IMAGE_TAG (default latest).
#   KIND_BIN                                kind binary (default `kind`); point it
#                                           at a kind that is not on PATH.
#   KIND_EXPERIMENTAL_PROVIDER              kind provider (default podman).
#
# Pin N, the overlay, and the host when comparing before and after numbers.

set -euo pipefail

# Resolve the script path before changing directory, so the --inner
# re-invocation and usage text do not depend on the caller's cwd.
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "${SCRIPT_PATH}")/../.." && pwd)"
cd "${ROOT}"

CLUSTER_CREATED=0
CLUSTER_KEPT=0
CLUSTER_NAME=""
KIND_BIN="${KIND_BIN:-kind}"
KIND_LAUNCHER=()
# Deploy state torn down by cleanup_deploy: the kubectl port-forward to the
# gateway, the Helm release, and the temp dir holding the isolated CLI config
# (including the client TLS key).
PORTFORWARD_PID=""
HELM_INSTALLED=0
CENSUS_WORKDIR=""
# The census owns one release in a fresh namespace, so a run never replaces or
# removes a deployment that already exists on the target context.
CENSUS_NAMESPACE=""
CENSUS_NAMESPACE_CREATED=0
CENSUS_RELEASE="openshell"
# supervisor.pool.maxInstancesPerMember set by
# deploy/helm/openshell/ci/values-supervisor-scale.yaml. The gateway refuses
# creates past this count, so a larger run fails mid-way.
MAX_SANDBOXES=256

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: $1 is required" >&2
    exit 1
  fi
}

usage() {
  sed -n '/^# Usage:/,/^# Pin N/p' "${SCRIPT_PATH}" | sed 's/^# \{0,1\}//'
}

cleanup_cluster() {
  if [[ "${CLUSTER_CREATED}" == "1" && "${CLUSTER_KEPT}" != "1" ]]; then
    echo "Deleting kind cluster ${CLUSTER_NAME}..."
    "${KIND_LAUNCHER[@]+"${KIND_LAUNCHER[@]}"}" "${KIND_BIN}" delete cluster \
      --name "${CLUSTER_NAME}" || true
  fi
}

# Tear down what run_outer deployed: the gateway port-forward, the Helm
# release, its namespace, and the isolated CLI config dir. The kind cluster
# itself stays; cleanup_cluster owns its lifecycle.
cleanup_deploy() {
  if [[ -n "${PORTFORWARD_PID}" ]]; then
    kill "${PORTFORWARD_PID}" >/dev/null 2>&1 || true
    wait "${PORTFORWARD_PID}" >/dev/null 2>&1 || true
    PORTFORWARD_PID=""
  fi
  if [[ "${HELM_INSTALLED}" == "1" && -n "${OPENSHELL_E2E_KUBE_CONTEXT:-}" ]]; then
    helm --kube-context "${OPENSHELL_E2E_KUBE_CONTEXT}" uninstall "${CENSUS_RELEASE}" \
      --namespace "${CENSUS_NAMESPACE}" --wait --timeout 60s >/dev/null 2>&1 || true
    HELM_INSTALLED=0
  fi
  if [[ "${CENSUS_NAMESPACE_CREATED}" == "1" && -n "${OPENSHELL_E2E_KUBE_CONTEXT:-}" ]]; then
    kubectl --context "${OPENSHELL_E2E_KUBE_CONTEXT}" delete namespace \
      "${CENSUS_NAMESPACE}" --wait=false >/dev/null 2>&1 || true
    CENSUS_NAMESPACE_CREATED=0
  fi
  if [[ -n "${CENSUS_WORKDIR}" ]]; then
    rm -rf "${CENSUS_WORKDIR}"
    CENSUS_WORKDIR=""
  fi
}

# Helm values layered on the chart, in order: the shared supervisor topology,
# the raised pool limit, then the client TLS the shared supervisor requires.
census_overlay() {
  printf '%s' \
    "${ROOT}/deploy/helm/openshell/ci/values-supervisor.yaml:${ROOT}/deploy/helm/openshell/ci/values-supervisor-scale.yaml:${ROOT}/deploy/helm/openshell/ci/values-tls-port-forward.yaml"
}

# Pick a free local TCP port for the gateway port-forward.
census_pick_port() {
  python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()'
}

# Build the three chart images with a docker-compatible engine and load them
# into the kind cluster behind the given context. Used when the census builds
# its own images but the Podman prebuild path did not run (for example a kind
# cluster on the Docker provider, or a pre-existing context).
census_build_images() {
  local engine="$1" registry="$2" tag="$3" results_dir="$4" context="$5"
  local component kind_cluster

  require_cmd "${engine}"
  for component in gateway supervisor sandbox; do
    CONTAINER_ENGINE="${engine}" IMAGE_REGISTRY="${registry}" IMAGE_TAG="${tag}" \
      bash "${ROOT}/tasks/scripts/docker-build-image.sh" "${component}"
  done
  case "${context}" in
    kind-*)
      kind_cluster="${context#kind-}"
      require_cmd "${KIND_BIN}"
      for component in gateway supervisor sandbox; do
        "${engine}" save -o "${results_dir}/${component}.tar" \
          "${registry}/${component}:${tag}"
        "${KIND_BIN}" load image-archive "${results_dir}/${component}.tar" \
          --name "${kind_cluster}"
        rm -f "${results_dir}/${component}.tar"
      done
      ;;
    *)
      echo "WARNING: context ${context} is not a kind cluster; the images were built but not loaded, so its nodes must already have ${registry}/{gateway,supervisor,sandbox}:${tag}" >&2
      ;;
  esac
}

# Deploy the chart with the census overlay layered on the skaffold values,
# mirroring the deploy the removed e2e wrapper used to perform (#6583).
census_deploy_chart() {
  local context="$1" registry="$2" tag="$3"
  local values_file
  local -a values_args extra_files

  values_args=(--values "${ROOT}/deploy/helm/openshell/ci/values-skaffold.yaml")
  IFS=':' read -r -a extra_files <<<"${OPENSHELL_E2E_KUBE_EXTRA_VALUES}"
  for values_file in "${extra_files[@]}"; do
    [[ -n "${values_file}" ]] || continue
    [[ "${values_file}" == /* ]] || values_file="${ROOT}/${values_file}"
    values_args+=(--values "${values_file}")
  done

  echo "Installing Helm chart (release=${CENSUS_RELEASE}, namespace=${CENSUS_NAMESPACE}, registry=${registry}, tag=${tag})..."
  helm --kube-context "${context}" upgrade --install "${CENSUS_RELEASE}" \
    "${ROOT}/deploy/helm/openshell" \
    --namespace "${CENSUS_NAMESPACE}" --create-namespace \
    "${values_args[@]}" \
    --set fullnameOverride=openshell \
    --set-string "global.image.registry=${registry}" \
    --set-string "global.image.tag=${tag}" \
    --set-string "gateway.image.repository=gateway" \
    --set-string "supervisor.image.repository=supervisor" \
    --set-string "sandboxRuntime.image.repository=sandbox" \
    --set "server.telemetryEnabled=${OPENSHELL_TELEMETRY_ENABLED:-false}" \
    --set "supervisor.sandboxRuntime.networkPolicyEnforced=true" \
    --wait --timeout 5m
  HELM_INSTALLED=1
}

# Start `kubectl port-forward svc/openshell` and wait until it accepts TCP.
# The overlay keeps gateway TLS on, so a plaintext HTTP probe would be reset
# by the TLS listener; only the TCP accept is checkable without the client
# certificate.
census_start_portforward() {
  local context="$1" port="$2"
  local elapsed=0 timeout=30
  local log="${CENSUS_WORKDIR}/portforward.log"

  echo "Starting kubectl port-forward svc/${CENSUS_RELEASE} ${port}:8080..."
  kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" port-forward \
    "svc/${CENSUS_RELEASE}" "${port}:8080" >"${log}" 2>&1 &
  PORTFORWARD_PID=$!

  while (( elapsed < timeout )); do
    if ! kill -0 "${PORTFORWARD_PID}" 2>/dev/null; then
      echo "ERROR: kubectl port-forward exited before becoming reachable" >&2
      cat "${log}" >&2 || true
      return 1
    fi
    if (exec 3<>"/dev/tcp/127.0.0.1/${port}") 2>/dev/null; then
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "ERROR: port-forward did not accept TCP within ${timeout}s" >&2
  cat "${log}" >&2 || true
  return 1
}

# Register an mTLS CLI gateway under an isolated XDG_CONFIG_HOME using the
# chart-generated client certificate from the openshell-client-tls secret, in
# the metadata.json format the CLI reads.
census_register_mtls_gateway() {
  local config_home="$1" name="$2" port="$3" context="$4"
  local gateway_dir="${config_home}/openshell/gateways/${name}"

  mkdir -p "${gateway_dir}/mtls"
  kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" get secret openshell-client-tls \
    -o jsonpath='{.data.ca\.crt}' | base64 -d >"${gateway_dir}/mtls/ca.crt"
  kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" get secret openshell-client-tls \
    -o jsonpath='{.data.tls\.crt}' | base64 -d >"${gateway_dir}/mtls/tls.crt"
  kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" get secret openshell-client-tls \
    -o jsonpath='{.data.tls\.key}' | base64 -d >"${gateway_dir}/mtls/tls.key"
  cat >"${gateway_dir}/metadata.json" <<EOF
{
  "name": "${name}",
  "gateway_endpoint": "https://127.0.0.1:${port}",
  "is_remote": false,
  "gateway_port": ${port}
}
EOF
  printf '%s' "${name}" >"${config_home}/openshell/active_gateway"
}

# Shared supervisor pool members are TCP-ready before they attach to the
# gateway, and the gateway refuses sandbox creates until a member attaches,
# so wait for the attach log line before handing control to the census.
census_wait_for_supervisors() {
  local context="$1"
  local selector="app.kubernetes.io/instance=${CENSUS_RELEASE},app.kubernetes.io/component=supervisor"
  local elapsed=0 timeout=180
  local pods pod attached
  local -a pod_list

  pods="$(kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" get pods -l "${selector}" \
    -o name 2>/dev/null || true)"
  [[ -n "${pods}" ]] || return 0

  echo "Waiting for shared supervisor pool members to attach to the gateway..."
  while (( elapsed < timeout )); do
    pods="$(kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" get pods -l "${selector}" \
      -o name 2>/dev/null || true)"
    mapfile -t pod_list <<<"${pods}"
    attached=1
    for pod in "${pod_list[@]}"; do
      [[ -n "${pod}" ]] || continue
      if ! kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" logs "${pod}" -c supervisor \
        2>/dev/null | grep -q "gateway accepted the supervisor host"; then
        attached=0
        break
      fi
    done
    if [[ -n "${pods}" && "${attached}" == "1" ]]; then
      # Placement reads the membership record the gateway writes after attach.
      sleep 2
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  echo "ERROR: shared supervisor pool members did not attach within ${timeout}s" >&2
  kubectl --context "${context}" -n "${CENSUS_NAMESPACE}" get pods -l "${selector}" -o wide >&2 || true
  return 1
}

# Emit the census from inside a container that shares the supervisor's process
# namespace. Every line is prefixed with `CENSUS ` so the host can drop any
# kubectl noise from the captured output.
census_remote_script() {
  cat <<'REMOTE'
set -euo pipefail
# Give `kubectl debug --attach` time to connect before the container exits.
sleep 2
status=/proc/1/status
fds=/proc/1/fd
tasks=/proc/1/task
vm_rss_kib=$(awk '/^VmRSS:/ {print $2}' "$status")
fd_count=0
for _ in "$fds"/*; do fd_count=$((fd_count + 1)); done
socket_count=0
for fd in "$fds"/*; do
  link=$(readlink "$fd" 2>/dev/null || true)
  case "$link" in
    socket:\[*\]) socket_count=$((socket_count + 1)) ;;
  esac
done
table_count() {
  if [ -r "$1" ]; then
    lines=$(wc -l < "$1")
    if [ "$lines" -gt 0 ]; then
      printf '%s\n' "$((lines - 1))"
      return 0
    fi
  fi
  printf '0\n'
}
printf 'CENSUS vm_rss_kib=%s\n' "$vm_rss_kib"
printf 'CENSUS fd_count=%s\n' "$fd_count"
printf 'CENSUS socket_count=%s\n' "$socket_count"
# The /proc/1/net tables describe the whole pod network namespace, not the
# supervisor process, so their keys say so: they count TIME_WAIT sockets and
# anything else in the netns and can exceed the process-scoped socket_count.
printf 'CENSUS netns_tcp_sockets=%s\n' "$(table_count /proc/1/net/tcp)"
printf 'CENSUS netns_tcp6_sockets=%s\n' "$(table_count /proc/1/net/tcp6)"
printf 'CENSUS netns_udp_sockets=%s\n' "$(table_count /proc/1/net/udp)"
printf 'CENSUS netns_udp6_sockets=%s\n' "$(table_count /proc/1/net/udp6)"
printf 'CENSUS netns_unix_sockets=%s\n' "$(table_count /proc/1/net/unix)"
skipped_threads=0
for task in "$tasks"/*; do
  tid=${task##*/}
  # The task can exit between the directory listing and this read. That is the
  # churn the census measures, so count and skip the vanished tid instead of
  # aborting.
  name=$(cat "$task/comm" 2>/dev/null) || { skipped_threads=$((skipped_threads + 1)); continue; }
  printf 'CENSUS thread=%s\t%s\n' "$tid" "$name"
done
printf 'CENSUS skipped_threads=%s\n' "$skipped_threads"
REMOTE
}

# Sample the supervisor through an ephemeral container that targets the
# supervisor container. The custom spec runs the debug container as the
# supervisor's own non-root user, which satisfies the pod's runAsNonRoot, and
# adds CAP_SYS_PTRACE so /proc/1/fd stays readable under Yama ptrace limits.
census_sample() {
  local context="$1" namespace="$2" pod="$3" image="$4" custom="$5" script
  script="$(census_remote_script)"
  kubectl --context "${context}" -n "${namespace}" debug "pod/${pod}" \
    --target=supervisor --image="${image}" --custom="${custom}" --attach=true \
    -- sh -c "${script}" | sed -n 's/^CENSUS //p'
}

# Turn the sampled `key=value` and `thread=<tid>\t<name>` lines into JSON.
census_to_json() {
  jq -Rn '
    [inputs | select(length > 0)] as $lines
    | reduce $lines[] as $line
        ({thread_names: {}};
         if ($line | startswith("thread=")) then
           ($line | ltrimstr("thread=") | split("\t")) as $parts
           | .thread_names[$parts[0]] = $parts[1]
         else
           ($line | split("=")) as $parts
           | .[$parts[0]] = ($parts[1] | tonumber? // $parts[1])
         end)
    | . + {thread_count: (.thread_names | length)}
  '
}

run_census() {
  require_cmd kubectl
  require_cmd jq

  local count="${OPENSHELL_CENSUS_SANDBOXES:-8}"
  local settle_seconds="${OPENSHELL_CENSUS_SETTLE_SECONDS:-30}"
  local sample_interval="${OPENSHELL_CENSUS_SAMPLE_INTERVAL_SECONDS:-5}"
  local max_samples="${OPENSHELL_CENSUS_MAX_SAMPLES:-6}"
  local debug_image="${OPENSHELL_CENSUS_DEBUG_IMAGE:-busybox@sha256:73aaf090f3d85aa34ee199857f03fa3a95c8ede2ffd4cc2cdb5b94e566b11662}"
  local sandbox_image="${OPENSHELL_CENSUS_SANDBOX_IMAGE:-}"
  local results_dir="${OPENSHELL_CENSUS_RESULTS_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/openshell/census}"
  local context="${OPENSHELL_E2E_KUBE_CONTEXT:?the outer census invocation must export OPENSHELL_E2E_KUBE_CONTEXT}"
  local namespace="${OPENSHELL_E2E_KUBE_NAMESPACE:?the outer census invocation must export OPENSHELL_E2E_KUBE_NAMESPACE}"
  local release="${OPENSHELL_E2E_KUBE_RELEASE:?the outer census invocation must export OPENSHELL_E2E_KUBE_RELEASE}"
  local cli="${OPENSHELL_BIN:-${ROOT}/target/debug/openshell}"
  local overlay run_id name pod node node_cpu raw sample_json samples
  local previous_threads threads settled attempt created result_file
  local run_as_user run_as_non_root custom_spec
  local -a names create_args

  overlay="$(census_overlay)"
  # Sandbox names are capped at 19 characters by the gateway, so the run id is
  # a hex timestamp, not a decimal epoch plus pid.
  run_id="$(printf 'c-%x' "$(date -u +%s)")"
  mkdir -p "${results_dir}"

  names=()
  for ((attempt = 1; attempt <= count; attempt += 1)); do
    name="${run_id}-${attempt}"
    create_args=(sandbox create --detach --name "${name}")
    if [[ -n "${sandbox_image}" ]]; then
      create_args+=(--from "${sandbox_image}")
    fi
    echo "Creating sandbox ${attempt}/${count}: ${name}"
    "${cli}" "${create_args[@]}" >/dev/null
    names+=("${name}")
  done
  created="${#names[@]}"

  pod="$(kubectl --context "${context}" -n "${namespace}" get pods \
    -l "app.kubernetes.io/instance=${release},app.kubernetes.io/component=supervisor" \
    --field-selector=status.phase=Running \
    -o jsonpath='{.items[0].metadata.name}')"
  if [[ -z "${pod}" ]]; then
    echo "ERROR: no running supervisor pod in namespace ${namespace}" >&2
    exit 1
  fi
  node="$(kubectl --context "${context}" -n "${namespace}" get "pod/${pod}" \
    -o jsonpath='{.spec.nodeName}')"
  node_cpu="$(kubectl --context "${context}" get node "${node}" \
    -o jsonpath='{.status.capacity.cpu}')"
  # A cluster this script did not create keeps the maxPods and pod CIDR it was
  # created with (kind defaults: 110 pods, a /24 per node), so the node's real
  # pod budget gates the run instead of the overlay's pool cap. System pods
  # already occupy some of it.
  node_pod_budget="$(kubectl --context "${context}" get node "${node}" \
    -o jsonpath='{.status.allocatable.pods}')"
  if [[ -n "${node_pod_budget}" ]] \
     && (( count + 10 > node_pod_budget )); then
    echo "ERROR: node ${node} can host ${node_pod_budget} pods, leaving fewer than ${count} sandboxes plus the cluster's own pods; recreate the kind cluster with this script's node config or lower the sandbox count" >&2
    exit 1
  fi

  run_as_user="$(kubectl --context "${context}" -n "${namespace}" get "pod/${pod}" \
    -o jsonpath='{.spec.securityContext.runAsUser}')"
  run_as_non_root="$(kubectl --context "${context}" -n "${namespace}" get "pod/${pod}" \
    -o jsonpath='{.spec.securityContext.runAsNonRoot}')"
  # When the pod sets an explicit UID, the debug container runs as the
  # supervisor's own user, which satisfies the pod's runAsNonRoot and its
  # /proc/1 ownership. Without one (for example an OpenShift SCC assigns a
  # per-namespace range), pinning a guess would fail admission; the container
  # then omits runAsUser and lets the cluster decide, relying on the added
  # CAP_SYS_PTRACE (not a shared UID) for /proc/1 access.
  run_as_non_root="${run_as_non_root:-false}"
  if [[ -n "${run_as_user}" ]]; then
    run_as_user_line="  runAsUser: ${run_as_user}"
    run_as_non_root_line="  runAsNonRoot: ${run_as_non_root}"
  else
    run_as_user_line=""
    run_as_non_root_line=""
  fi
  custom_spec="$(mktemp "${results_dir}/openshell-census-debug.XXXXXX.yaml")"
  cat >"${custom_spec}" <<EOF
securityContext:
${run_as_user_line}
${run_as_non_root_line}
  allowPrivilegeEscalation: false
  capabilities:
    add: ["SYS_PTRACE"]
    drop: ["ALL"]
EOF

  echo "Waiting ${settle_seconds}s for ${created} sandboxes to settle on ${pod}..."
  sleep "${settle_seconds}"

  samples='[]'
  previous_threads=''
  settled=false
  stable=0
  for ((attempt = 1; attempt <= max_samples; attempt += 1)); do
    echo "Census sample ${attempt}/${max_samples}..."
    raw="$(census_sample "${context}" "${namespace}" "${pod}" "${debug_image}" "${custom_spec}")"
    if [[ -z "${raw}" ]]; then
      echo "ERROR: census returned no data; does the debug image have a shell?" >&2
      exit 1
    fi
    sample_json="$(census_to_json <<<"${raw}")"
    samples="$(jq -c --argjson sample "${sample_json}" '. + [$sample]' <<<"${samples}")"
    threads="$(jq -cS '.thread_names | keys' <<<"${sample_json}")"
    skipped="$(jq -r '.skipped_threads // 0' <<<"${sample_json}")"
    # Same rule as the rig's settled_threads: two consecutive identical thread
    # sets with no tid lost to churn between them count as settled, so a
    # replaced thread (one exits after its read, another spawns) still counts
    # as movement even when the count is unchanged.
    if [[ -n "${previous_threads}" && "${threads}" == "${previous_threads}" && "${skipped}" == "0" ]]; then
      stable=$((stable + 1))
      if [[ "${stable}" -ge 2 ]]; then
        settled=true
        break
      fi
    else
      stable=0
    fi
    previous_threads="${threads}"
    if [[ "${attempt}" -lt "${max_samples}" ]]; then
      sleep "${sample_interval}"
    fi
  done
  rm -f "${custom_spec}"

  result_file="${results_dir}/census-$(date -u +%Y%m%dT%H%M%SZ)-n${count}.json"
  jq -n \
    --argjson schema_version 1 \
    --arg generated_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg cluster "${OPENSHELL_CENSUS_CLUSTER:-}" \
    --arg context "${context}" \
    --arg namespace "${namespace}" \
    --arg supervisor_pod "${pod}" \
    --arg node "${node}" \
    --arg node_cpu_capacity "${node_cpu}" \
    --argjson requested_sandboxes "${count}" \
    --argjson created_sandboxes "${created}" \
    --argjson settle_seconds "${settle_seconds}" \
    --argjson sample_interval_seconds "${sample_interval}" \
    --arg debug_image "${debug_image}" \
    --arg overlay "${overlay}" \
    --argjson settled "${settled}" \
    --argjson samples "${samples}" \
    '{
      schema_version: $schema_version,
      generated_at: $generated_at,
      cluster: $cluster,
      context: $context,
      namespace: $namespace,
      supervisor_pod: $supervisor_pod,
      node: $node,
      node_cpu_capacity: $node_cpu_capacity,
      requested_sandboxes: $requested_sandboxes,
      created_sandboxes: $created_sandboxes,
      settle_seconds: $settle_seconds,
      sample_interval_seconds: $sample_interval_seconds,
      debug_image: $debug_image,
      overlay: $overlay,
      settled: $settled,
      samples: $samples
    }' >"${result_file}"

  echo "Wrote ${result_file}"
  jq -r '"N=\(.created_sandboxes) threads=\(.samples[-1].thread_count) fds=\(.samples[-1].fd_count) sockets=\(.samples[-1].socket_count) vm_rss_kib=\(.samples[-1].vm_rss_kib) settled=\(.settled) node_cpu=\(.node_cpu_capacity)"' \
    "${result_file}"
}

run_outer() {
  local count="$1" keep_cluster="$2"
  local results_dir="${OPENSHELL_CENSUS_RESULTS_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/openshell/census}"
  local existing_values="${OPENSHELL_E2E_KUBE_EXTRA_VALUES:-}"

  require_cmd jq
  require_cmd helm
  require_cmd kubectl
  require_cmd python3
  if [[ -z "${OPENSHELL_BIN:-}" ]]; then
    require_cmd cargo
    echo "Building openshell CLI..."
    cargo build -p openshell-cli
    export OPENSHELL_BIN="${ROOT}/target/debug/openshell"
  fi

  CLUSTER_KEPT="${keep_cluster}"
  if [[ -n "${OPENSHELL_E2E_KUBE_CONTEXT:-}" ]]; then
    echo "Using existing kubectl context ${OPENSHELL_E2E_KUBE_CONTEXT}"
  else
    require_cmd "${KIND_BIN}"
    export KIND_EXPERIMENTAL_PROVIDER="${KIND_EXPERIMENTAL_PROVIDER:-podman}"
    require_cmd "${KIND_EXPERIMENTAL_PROVIDER}"

    # Rootless Podman needs delegated cgroups for the kind node containers.
    KIND_LAUNCHER=()
    if [[ "${KIND_EXPERIMENTAL_PROVIDER}" == "podman" ]] \
       && command -v systemd-run >/dev/null 2>&1 \
       && systemctl --user show-environment >/dev/null 2>&1; then
      KIND_LAUNCHER=(systemd-run --user --scope -p Delegate=yes --)
    fi

    CLUSTER_NAME="${OPENSHELL_CENSUS_CLUSTER:-openshell-census}"
    mkdir -p "${HOME}/.kube"
    local kubeconfig="${HOME}/.kube/kind-${CLUSTER_NAME}.yaml"
    local kind_config=""
    if "${KIND_BIN}" get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
      # The kubelet config below applies only when this script creates the
      # cluster; an existing cluster keeps the maxPods it was created with.
      echo "Reusing kind cluster ${CLUSTER_NAME}"
      "${KIND_BIN}" export kubeconfig --name "${CLUSTER_NAME}" --kubeconfig "${kubeconfig}"
    else
      echo "Creating kind cluster ${CLUSTER_NAME} (provider=${KIND_EXPERIMENTAL_PROVIDER})"
      # kind's defaults cap a single node below the 256 sandboxes the scale
      # overlay sizes for: kubelet maxPods is 110 and the node's pod CIDR is a
      # /24 (~250 addresses), so raise both. The controller-manager setting
      # must patch the ClusterConfiguration document: kind drops a kubeadm
      # patch that matches no document in the config it generates.
      kind_config="$(mktemp "${TMPDIR:-/tmp}/openshell-census-kind.XXXXXX.yaml")"
      cat >"${kind_config}" <<'KIND'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
kubeadmConfigPatches:
  - |
    kind: KubeletConfiguration
    maxPods: 512
  - |
    kind: ClusterConfiguration
    controllerManager:
      extraArgs:
        node-cidr-mask-size: "23"
KIND
      "${KIND_LAUNCHER[@]+"${KIND_LAUNCHER[@]}"}" "${KIND_BIN}" create cluster \
        --name "${CLUSTER_NAME}" --kubeconfig "${kubeconfig}" \
        --config "${kind_config}" --wait 120s
      rm -f "${kind_config}"
      CLUSTER_CREATED=1
    fi
    export KUBECONFIG="${kubeconfig}"
    export OPENSHELL_E2E_KUBE_CONTEXT="kind-${CLUSTER_NAME}"
  fi

  # The overlay keeps gateway TLS on, so the gateway is registered with the
  # chart's client certificate and the port-forward health check is TCP-only
  # instead of plaintext curls against the TLS listener.
  export OPENSHELL_E2E_KUBE_TLS=1
  # run_census creates this too, but it runs only in the --inner invocation,
  # after the image archives below have already been written here.
  mkdir -p "${results_dir}"
  local build_images="${OPENSHELL_E2E_KUBE_BUILD_IMAGES:-1}"
  if [[ "${build_images}" == "1" && -n "${CLUSTER_NAME:-}" \
        && "${KIND_EXPERIMENTAL_PROVIDER:-podman}" == "podman" ]]; then
    # Building through a Docker CLI (which a Podman-only host cannot satisfy)
    # is avoidable with the Podman provider: build and load the images here,
    # then deploy the already-loaded set below. The images the census measures
    # are the ones built from this checkout, so the image override variables
    # must not be set to something the script never loaded.
    if [[ -n "${GATEWAY_IMAGE:-}" || -n "${SUPERVISOR_IMAGE:-}" || -n "${SANDBOX_IMAGE:-}" ]]; then
      echo "ERROR: GATEWAY_IMAGE, SUPERVISOR_IMAGE, and SANDBOX_IMAGE must be unset when the script builds its own images; unset them, or set OPENSHELL_E2E_KUBE_BUILD_IMAGES=0 and load the images yourself" >&2
      exit 1
    fi
    local tag component
    tag="census-$(git -C "${ROOT}" rev-parse --short HEAD)"
    for component in gateway supervisor sandbox; do
      CONTAINER_ENGINE=podman IMAGE_REGISTRY=localhost/openshell IMAGE_TAG="${tag}" \
        bash "${ROOT}/tasks/scripts/docker-build-image.sh" "${component}"
      podman save -o "${results_dir}/${component}.tar" \
        "localhost/openshell/${component}:${tag}"
      "${KIND_BIN}" load image-archive "${results_dir}/${component}.tar" \
        --name "${CLUSTER_NAME}"
      rm -f "${results_dir}/${component}.tar"
    done
    export OPENSHELL_REGISTRY=localhost/openshell
    export IMAGE_TAG="${tag}"
    build_images=0
  fi

  # Registry and tag of the images the chart deploys. Both build paths export
  # OPENSHELL_REGISTRY/IMAGE_TAG for the set they built and loaded; without a
  # build the chart pulls the published images unless told otherwise.
  local registry tag
  if [[ "${build_images}" == "1" ]]; then
    local engine="${CONTAINER_ENGINE:-docker}"
    case "${engine}" in
      docker|podman) ;;
      *)
        echo "ERROR: CONTAINER_ENGINE must be docker or podman, got: ${engine}" >&2
        exit 1
        ;;
    esac
    registry="${OPENSHELL_REGISTRY:-localhost/openshell}"
    tag="${IMAGE_TAG:-census-$(git -C "${ROOT}" rev-parse --short HEAD)}"
    census_build_images "${engine}" "${registry}" "${tag}" "${results_dir}" \
      "${OPENSHELL_E2E_KUBE_CONTEXT}"
    export OPENSHELL_REGISTRY="${registry}"
    export IMAGE_TAG="${tag}"
  else
    registry="${OPENSHELL_REGISTRY:-ghcr.io/ai-openshell/openshell}"
    tag="${IMAGE_TAG:-latest}"
  fi
  export OPENSHELL_E2E_KUBE_EXTRA_VALUES
  OPENSHELL_E2E_KUBE_EXTRA_VALUES="$(census_overlay)${existing_values:+:${existing_values}}"

  export OPENSHELL_CENSUS_SANDBOXES="${count}"
  export OPENSHELL_CENSUS_CLUSTER="${CLUSTER_NAME:-${OPENSHELL_CENSUS_CLUSTER:-}}"
  export OPENSHELL_CENSUS_RESULTS_DIR="${results_dir}"

  echo "Deploying the chart with overlay:"
  echo "  ${OPENSHELL_E2E_KUBE_EXTRA_VALUES}"

  # The Kubernetes compute driver needs the upstream agent-sandbox CRDs and
  # controller; without them every gateway create 404s and no sandbox Pod
  # appears.
  bash "${ROOT}/tasks/scripts/install-agent-sandbox.sh" \
    --context "${OPENSHELL_E2E_KUBE_CONTEXT}"

  # Isolate the run from any existing deployment on the context. The release
  # name stays the chart's conventional one, but it lives in a namespace this
  # run creates and removes.
  CENSUS_NAMESPACE="$(printf 'openshell-census-%x-%x' "$$" "$(date +%s)")"
  if kubectl --context "${OPENSHELL_E2E_KUBE_CONTEXT}" get namespace \
    "${CENSUS_NAMESPACE}" >/dev/null 2>&1; then
    echo "ERROR: namespace ${CENSUS_NAMESPACE} already exists; refusing to reuse it" >&2
    exit 1
  fi
  CENSUS_NAMESPACE_CREATED=1

  census_deploy_chart "${OPENSHELL_E2E_KUBE_CONTEXT}" "${registry}" "${tag}"

  # Isolate the CLI's gateway registration from the developer's real config.
  CENSUS_WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/openshell-census-kube.XXXXXX")"
  export XDG_CONFIG_HOME="${CENSUS_WORKDIR}/config"
  export XDG_DATA_HOME="${CENSUS_WORKDIR}/data"

  local gateway_port gateway_name
  gateway_port="$(census_pick_port)"
  census_start_portforward "${OPENSHELL_E2E_KUBE_CONTEXT}" "${gateway_port}"
  gateway_name="openshell-census-${gateway_port}"
  census_register_mtls_gateway "${XDG_CONFIG_HOME}" "${gateway_name}" \
    "${gateway_port}" "${OPENSHELL_E2E_KUBE_CONTEXT}"
  export OPENSHELL_GATEWAY="${gateway_name}"

  census_wait_for_supervisors "${OPENSHELL_E2E_KUBE_CONTEXT}"

  echo "Importing example provider profiles from ${ROOT}/providers..."
  "${OPENSHELL_BIN}" provider profile import --from "${ROOT}/providers" --global

  export OPENSHELL_E2E_KUBE_NAMESPACE="${CENSUS_NAMESPACE}"
  export OPENSHELL_E2E_KUBE_RELEASE="${CENSUS_RELEASE}"

  bash "${SCRIPT_PATH}" --inner
}

main() {
  local count="${OPENSHELL_CENSUS_SANDBOXES:-8}"
  local keep_cluster="${OPENSHELL_CENSUS_KEEP_CLUSTER:-0}"
  local inner=0

  while (($# > 0)); do
    case "$1" in
      --inner)
        inner=1
        ;;
      --sandboxes)
        count="${2:?--sandboxes requires a value}"
        shift
        ;;
      --sandboxes=*)
        count="${1#*=}"
        ;;
      --keep-cluster)
        keep_cluster=1
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "ERROR: unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
    shift
  done

  if ! [[ "${count}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: sandbox count must be a positive integer, got: ${count}" >&2
    exit 2
  fi

  # A zero-sample census would write an empty result file and exit zero.
  if ! [[ "${OPENSHELL_CENSUS_MAX_SAMPLES:-6}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: OPENSHELL_CENSUS_MAX_SAMPLES must be a positive integer, got: ${OPENSHELL_CENSUS_MAX_SAMPLES}" >&2
    exit 2
  fi

  if ((count > MAX_SANDBOXES)); then
    echo "ERROR: sandbox count ${count} exceeds the ${MAX_SANDBOXES} sandboxes the scale overlay sizes the supervisor pool for (supervisor.pool.maxInstancesPerMember); lower --sandboxes" >&2
    exit 2
  fi

  if [[ "${inner}" == "1" ]]; then
    run_census
    return
  fi

  trap 'cleanup_deploy; cleanup_cluster' EXIT
  run_outer "${count}" "${keep_cluster}"
}

main "$@"
