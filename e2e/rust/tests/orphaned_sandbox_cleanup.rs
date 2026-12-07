// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for #6297: a gateway that restarts with a fresh
//! database reclaims the driver resources its previous instance created, and
//! leaves another gateway deployment's resources alone.
//!
//! The sweep depends on the gateway instance ID travelling from the server
//! through the driver launch `Configure` protocol into the driver's resource
//! labels and back through `ListSandboxes`, so it needs a real local container
//! driver. It runs on both the Docker and Podman lanes so the
//! `PodmanFactory` call site is covered too. The mock-driver coverage lives in
//! the server crate.

#![cfg(feature = "e2e-local-container-driver")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use openshell_e2e::harness::cli::{run_cli, wait_for_healthy, wait_for_sandbox_phase};
use openshell_e2e::harness::container::{ContainerEngine, e2e_driver};
use openshell_e2e::harness::gateway::ManagedGateway;
use openshell_e2e::harness::sandbox::{E2E_WORKLOAD_IMAGE, SandboxGuard};
use serial_test::serial;
use tokio::time::sleep;

const GATEWAY_READY_TIMEOUT: Duration = Duration::from_mins(2);
const RECLAIM_TIMEOUT: Duration = Duration::from_mins(1);
const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// The managed gateway for this run, or `None` when the run reuses an
/// existing endpoint and therefore does not own the gateway process.
fn managed_gateway() -> Option<ManagedGateway> {
    if !matches!(e2e_driver().as_deref(), Some("docker" | "podman")) {
        eprintln!(
            "Skipping orphaned sandbox cleanup: the e2e driver is not a local container driver"
        );
        return None;
    }
    let gateway = ManagedGateway::from_env().expect("load managed e2e gateway metadata");
    if gateway.is_none() {
        eprintln!("Skipping orphaned sandbox cleanup: the e2e gateway is not managed by this run");
    }
    gateway
}

async fn wait_until(
    timeout: Duration,
    mut check: impl FnMut() -> Result<bool, String>,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        let last = match check() {
            Ok(true) => return Ok(()),
            Ok(false) => String::from("condition is false"),
            Err(error) => error,
        };
        if Instant::now() >= deadline {
            return Err(format!("{last}; gave up after {timeout:?}"));
        }
        sleep(POLL_INTERVAL).await;
    }
}

async fn fetch_sandbox_id(name: &str) -> Result<String, String> {
    let (details, code) = run_cli(&["sandbox", "get", name, "--output", "json"]).await;
    if code != 0 {
        return Err(format!("sandbox get '{name}' failed: {details}"));
    }
    let value: serde_json::Value =
        serde_json::from_str(&details).map_err(|error| format!("parse sandbox JSON: {error}"))?;
    value
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("sandbox '{name}' has no id: {details}"))
}

fn container_ids(engine: &ContainerEngine, sandbox_id: &str) -> Result<Vec<String>, String> {
    let output = engine
        .command()
        .args([
            "ps",
            "-aq",
            "--filter",
            &format!("label=openshell.ai/sandbox-id={sandbox_id}"),
        ])
        .output()
        .map_err(|error| format!("list {} sandbox containers: {error}", engine.name()))?;
    if !output.status.success() {
        return Err(format!(
            "{} container query failed: {}",
            engine.name(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect())
}

/// The managed-sandbox label filters the active lane's compute driver uses
/// when it lists sandboxes. A fixture must match all of them to reach the
/// driver's snapshot, where the startup sweep can either reclaim or ignore it.
fn driver_listing_filters(engine: &ContainerEngine, namespace: &str) -> Vec<String> {
    match engine.name() {
        "podman" => vec![
            "openshell.managed=true".to_string(),
            "openshell.ai/isolation-role=sandbox".to_string(),
        ],
        _ => vec![
            "openshell.ai/managed-by=openshell".to_string(),
            "openshell.ai/isolation-role=sandbox".to_string(),
            format!("openshell.ai/sandbox-namespace={namespace}"),
        ],
    }
}

fn driver_lists_container(
    engine: &ContainerEngine,
    namespace: &str,
    container_id: &str,
) -> Result<bool, String> {
    let mut command = engine.command();
    // Full IDs: `run --detach` prints the untruncated ID, and the comparison
    // below must not match it against `ps`'s 12-character default.
    command.args(["ps", "--no-trunc", "-aq"]);
    for filter in driver_listing_filters(engine, namespace) {
        command.arg("--filter").arg(format!("label={filter}"));
    }
    let output = command
        .output()
        .map_err(|error| format!("list {} driver-managed containers: {error}", engine.name()))?;
    if !output.status.success() {
        return Err(format!(
            "{} container query failed: {}",
            engine.name(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .any(|line| line == container_id))
}

fn environment_path(name: &str) -> Result<PathBuf, String> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| format!("{name} must be set for the managed e2e gateway"))
}

/// A gateway handle that starts on `database` instead of the wrapper's
/// database, which is how a deployment loses its sandbox records between runs.
fn gateway_with_fresh_database(
    directory: &Path,
    database: &Path,
) -> Result<ManagedGateway, String> {
    let args_file = environment_path("OPENSHELL_E2E_GATEWAY_ARGS_FILE")?;
    let raw = std::fs::read(&args_file)
        .map_err(|error| format!("read gateway args '{}': {error}", args_file.display()))?;
    let mut args = raw
        .split(|byte| *byte == 0)
        .filter(|arg| !arg.is_empty())
        .map(|arg| {
            String::from_utf8(arg.to_vec())
                .map_err(|error| format!("gateway args are not UTF-8: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let index = args
        .iter()
        .position(|arg| arg == "--db-url")
        .ok_or_else(|| "gateway args have no --db-url".to_string())?;
    let value = args
        .get_mut(index + 1)
        .ok_or_else(|| "--db-url has no value".to_string())?;
    *value = format!("sqlite:{}?mode=rwc", database.display());

    let mut encoded = Vec::new();
    for arg in &args {
        encoded.extend_from_slice(arg.as_bytes());
        encoded.push(0);
    }
    let restarted_args = directory.join("gateway.args");
    std::fs::write(&restarted_args, encoded)
        .map_err(|error| format!("write gateway args '{}': {error}", restarted_args.display()))?;

    Ok(ManagedGateway::new(
        environment_path("OPENSHELL_E2E_GATEWAY_BIN")?,
        restarted_args,
        environment_path("OPENSHELL_E2E_GATEWAY_LOG")?,
        environment_path("OPENSHELL_E2E_GATEWAY_PID_FILE")?,
    ))
}

fn current_time_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

/// A container that looks like another gateway deployment's sandbox: same
/// daemon and namespace, different instance ID.
fn start_foreign_sandbox_container(
    engine: &ContainerEngine,
    namespace: &str,
) -> Result<String, String> {
    let unique = current_time_nanos();
    let labels = [
        "openshell.ai/managed-by=openshell".to_string(),
        "openshell.ai/isolation-role=sandbox".to_string(),
        // The Podman driver lists managed sandboxes by this label; without it
        // the fixture never reaches `ListSandboxes` on that lane.
        "openshell.managed=true".to_string(),
        format!("openshell.ai/sandbox-id=sb-foreign-{unique}"),
        format!("openshell.ai/sandbox-name=foreign-{unique}"),
        format!("openshell.ai/sandbox-namespace={namespace}"),
        "openshell.ai/gateway-id=another-gateway-instance".to_string(),
    ];
    let mut command = engine.command();
    command.args(["run", "--detach", "--network", "none"]);
    for label in &labels {
        command.arg("--label").arg(label);
    }
    command.args(["--entrypoint", "sleep", E2E_WORKLOAD_IMAGE, "300"]);
    let output = command
        .output()
        .map_err(|error| format!("start {} foreign sandbox container: {error}", engine.name()))?;
    if !output.status.success() {
        return Err(format!(
            "{} foreign sandbox container failed: {}",
            engine.name(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn remove_container(engine: &ContainerEngine, container_id: &str) {
    let _ = engine.command().args(["rm", "-f", container_id]).output();
}

fn container_exists(engine: &ContainerEngine, container_id: &str) -> Result<bool, String> {
    let output = engine
        .command()
        .args(["inspect", "--format", "{{.Id}}", container_id])
        .output()
        .map_err(|error| format!("inspect {} container: {error}", engine.name()))?;
    Ok(output.status.success())
}

#[tokio::test]
#[serial(orphaned_sandbox_cleanup)]
async fn fresh_database_gateway_reclaims_its_previous_instance_resources() {
    let Some(gateway) = managed_gateway() else {
        return;
    };
    gateway.start().expect("start the managed e2e gateway");
    wait_for_healthy(GATEWAY_READY_TIMEOUT)
        .await
        .expect("gateway should start healthy");

    let engine = ContainerEngine::from_env().expect("resolve the e2e container engine");
    let mut sandbox = SandboxGuard::create_detached_main(&["sleep", "3600"])
        .await
        .expect("create a long-running sandbox");
    wait_for_sandbox_phase(&sandbox.name, "Ready", GATEWAY_READY_TIMEOUT)
        .await
        .expect("the sandbox should become ready");
    let sandbox_id = fetch_sandbox_id(&sandbox.name)
        .await
        .expect("read the sandbox id");
    wait_until(RECLAIM_TIMEOUT, || {
        let ids = container_ids(&engine, &sandbox_id)?;
        Ok(!ids.is_empty())
    })
    .await
    .expect("the sandbox should have a Docker container");

    // Kill the gateway without its shutdown sweep, then start a new instance
    // with an empty database. Only the resource labels can reconnect the
    // container to this deployment.
    gateway.kill().expect("kill the managed e2e gateway");
    let workspace = tempfile::tempdir().expect("create a workspace for the fresh database");
    let restarted =
        gateway_with_fresh_database(workspace.path(), &workspace.path().join("gateway.db"))
            .expect("build a gateway handle with a fresh database");
    restarted
        .start()
        .expect("start the gateway with a fresh database");
    wait_for_healthy(GATEWAY_READY_TIMEOUT)
        .await
        .expect("the restarted gateway should become healthy");

    wait_until(RECLAIM_TIMEOUT, || {
        let ids = container_ids(&engine, &sandbox_id)?;
        Ok(ids.is_empty())
    })
    .await
    .expect("the restarted gateway should reclaim its orphaned sandbox container");

    sandbox.cleanup().await;

    // ManagedGateway's Drop restarts whatever handle it owns. Stop the
    // fresh-database gateway and restart the wrapper's original handle so the
    // next serial test does not inherit a gateway whose database directory is
    // about to be deleted with this temporary workspace.
    restarted
        .stop()
        .expect("stop the fresh-database e2e gateway");
    gateway.start().expect("restore the managed e2e gateway");
}

#[tokio::test]
#[serial(orphaned_sandbox_cleanup)]
async fn fresh_database_gateway_leaves_another_deployments_resources_alone() {
    let Some(gateway) = managed_gateway() else {
        return;
    };
    gateway.start().expect("start the managed e2e gateway");
    wait_for_healthy(GATEWAY_READY_TIMEOUT)
        .await
        .expect("gateway should start healthy");

    let engine = ContainerEngine::from_env().expect("resolve the e2e container engine");
    let namespace = std::env::var("OPENSHELL_E2E_SANDBOX_NAMESPACE")
        .expect("OPENSHELL_E2E_SANDBOX_NAMESPACE must be set for the local-container e2e lane");
    let foreign = start_foreign_sandbox_container(&engine, &namespace)
        .expect("start a container owned by another gateway deployment");
    assert!(
        driver_lists_container(&engine, &namespace, &foreign)
            .expect("query the driver-visible container set"),
        "the foreign fixture must match the driver's own listing filters; otherwise \
         its survival assertion proves nothing"
    );

    gateway.kill().expect("kill the managed e2e gateway");
    let workspace = tempfile::tempdir().expect("create a workspace for the fresh database");
    let restarted =
        gateway_with_fresh_database(workspace.path(), &workspace.path().join("gateway.db"))
            .expect("build a gateway handle with a fresh database");
    restarted
        .start()
        .expect("start the gateway with a fresh database");
    wait_for_healthy(GATEWAY_READY_TIMEOUT)
        .await
        .expect("the restarted gateway should become healthy");

    // Give the startup sweep the same window it gets in the reclaim test.
    sleep(Duration::from_secs(5)).await;
    let survives = container_exists(&engine, &foreign).expect("inspect the foreign container");
    remove_container(&engine, &foreign);
    assert!(
        survives,
        "the startup sweep must not remove another gateway deployment's container"
    );

    // See the reclaim test: leave the wrapper's original gateway running, not
    // the fresh-database instance backed by this temporary workspace.
    restarted
        .stop()
        .expect("stop the fresh-database e2e gateway");
    gateway.start().expect("restore the managed e2e gateway");
}
