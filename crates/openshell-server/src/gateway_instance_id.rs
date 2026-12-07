// SPDX-License-Identifier: Apache-2.0

//! Stable identity for one gateway deployment.
//!
//! A gateway mints a UUID the first time it starts for a given name and state
//! directory, and reuses it across restarts. Compute drivers stamp it on the
//! resources they create, so a restarted gateway can recognize its own
//! leftovers after its database is gone.
//!
//! The identity lives outside the database on purpose: the deployments this
//! serves recreate their database on every start while the state directory
//! survives.
//!
//! Two gateways that share a state directory and name (every unnamed gateway
//! is `openshell`) would share the identity, and one gateway's startup cleanup
//! would then destroy the other's live workloads. The gateway therefore holds
//! an exclusive advisory lock for its process lifetime. The lock lives on a
//! sibling `<name>.lock` file, because the atomic rename that writes the
//! identity moves the inode and would otherwise leave a second gateway holding
//! a lock on a file no one else opens. The identity lives on a sibling
//! `<name>.id` file so a gateway whose name ends in `.lock` can never write
//! over another gateway's lock. The second gateway to start falls back to an
//! ephemeral identity: it still labels its own resources, but its cleanup
//! never matches anything, so it can never destroy another gateway's
//! resources.

use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::hash::{Hash as _, Hasher as _};
use std::io::Write as _;
use std::path::Path;

use nix::fcntl::{Flock, FlockArg};
use tracing::warn;
use uuid::Uuid;

/// A gateway deployment's instance identity, with the lock that protects it
/// held until this value drops.
pub struct GatewayInstanceId {
    id: String,
    /// Held for the process lifetime so a second gateway sharing the state
    /// directory and name degrades to an ephemeral identity.
    _lock: Option<Flock<File>>,
}

impl GatewayInstanceId {
    /// Resolve the identity for `gateway_name` under the gateway state
    /// directory, falling back to an ephemeral identity when it cannot be
    /// persisted or is already locked.
    pub fn resolve(gateway_name: &str) -> Self {
        match openshell_core::paths::openshell_state_dir() {
            Ok(state_dir) => Self::resolve_at(&state_dir.join("instances"), gateway_name),
            Err(error) => {
                warn!(
                    gateway_name,
                    %error,
                    "cannot locate the gateway state directory; using an ephemeral gateway instance ID"
                );
                Self::ephemeral(None)
            }
        }
    }

    /// The identity as a label value ready for drivers.
    pub fn as_str(&self) -> &str {
        &self.id
    }

    fn ephemeral(lock: Option<Flock<File>>) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            _lock: lock,
        }
    }

    /// Resolve under `directory`. Tests use this to avoid the process-wide
    /// state directory.
    fn resolve_at(directory: &Path, gateway_name: &str) -> Self {
        let stem = instance_file_stem(gateway_name);
        let lock = match acquire_lock(&directory.join(format!("{stem}.lock"))) {
            Ok(lock) => lock,
            Err(LockError::Contended) => {
                warn!(
                    gateway_name,
                    "another gateway holds this gateway instance ID; using an ephemeral one"
                );
                return Self::ephemeral(None);
            }
            Err(LockError::Io(error)) => {
                warn!(
                    gateway_name,
                    %error,
                    "cannot lock the gateway instance ID; using an ephemeral one"
                );
                return Self::ephemeral(None);
            }
        };
        match read_or_create(&directory.join(format!("{stem}.id"))) {
            Ok(id) => Self {
                id,
                _lock: Some(lock),
            },
            Err(error) => {
                warn!(
                    gateway_name,
                    %error,
                    "cannot read or create the gateway instance ID; using an ephemeral one"
                );
                Self::ephemeral(Some(lock))
            }
        }
    }
}

/// A filesystem-safe, collision-resistant file name for `gateway_name`.
///
/// Gateway names are free-form, so escape everything that is not safe in a
/// file name. A long escaped name keeps a bounded prefix plus a digest of the
/// whole escaped name, because two names sharing a long prefix would otherwise
/// resolve the same persisted identity: sequentially, a gateway starting after
/// the other exits would read the other's identity and then reclaim the other
/// gateway's labeled resources.
fn instance_file_stem(gateway_name: &str) -> String {
    const MAX_PREFIX_BYTES: usize = 150;

    let mut stem = String::new();
    for byte in gateway_name.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-') {
            stem.push(char::from(byte));
        } else {
            let _ = write!(stem, "%{byte:02x}");
        }
    }
    if stem.is_empty() {
        return "default".to_string();
    }
    if stem.len() <= MAX_PREFIX_BYTES {
        return stem;
    }
    let mut hasher = DefaultHasher::new();
    stem.hash(&mut hasher);
    // Everything above is ASCII, so this prefix boundary is a char boundary.
    stem.truncate(MAX_PREFIX_BYTES);
    let _ = write!(stem, "-{:016x}", hasher.finish());
    stem
}

enum LockError {
    Contended,
    Io(std::io::Error),
}

/// Take an exclusive, non-blocking advisory lock on `path`, creating the file
/// and its directory when needed. The lock lives as long as the returned
/// value.
fn acquire_lock(path: &Path) -> Result<Flock<File>, LockError> {
    let directory = path
        .parent()
        .ok_or_else(|| LockError::Io(invalid_path(path)))?;
    openshell_core::paths::create_dir_restricted(directory)
        .map_err(|error| LockError::Io(std::io::Error::other(error.to_string())))?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(LockError::Io)?;
    match Flock::lock(file, FlockArg::LockExclusiveNonblock) {
        Ok(lock) => Ok(lock),
        Err((_, nix::errno::Errno::EWOULDBLOCK)) => Err(LockError::Contended),
        Err((_, error)) => Err(LockError::Io(std::io::Error::from_raw_os_error(
            error as i32,
        ))),
    }
}

/// Read the persisted identity, or create one atomically.
///
/// Only a missing file or invalid content mints a new identity. Any other read
/// failure is returned to the caller, which degrades to an ephemeral identity
/// instead of rotating a possibly intact identity and orphaning everything
/// labeled with the previous one.
fn read_or_create(path: &Path) -> std::io::Result<String> {
    match std::fs::read_to_string(path) {
        Ok(contents) => {
            let trimmed = contents.trim();
            if !trimmed.is_empty() && openshell_core::resource_admission::valid_label_value(trimmed)
            {
                return Ok(trimmed.to_string());
            }
            if !trimmed.is_empty() {
                warn!(
                    path = %path.display(),
                    "ignoring an invalid gateway instance ID file"
                );
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let id = Uuid::new_v4().to_string();
    write_atomically(path, id.as_bytes())?;
    Ok(id)
}

/// Write `contents` to `path` through a temporary file so readers never see a
/// partial identity.
fn write_atomically(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let directory = path.parent().ok_or_else(|| invalid_path(path))?;
    let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
    temporary.write_all(contents)?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn invalid_path(path: &Path) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("{} has no parent directory", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn is_uuid(id: &str) -> bool {
        Uuid::parse_str(id).is_ok()
    }

    #[test]
    fn gateway_instance_identity_persists_across_resolutions() {
        let directory = tempfile::tempdir().unwrap();
        let first = GatewayInstanceId::resolve_at(directory.path(), "openshell");
        let id = first.as_str().to_string();
        assert!(is_uuid(&id), "{id}");
        drop(first);

        let second = GatewayInstanceId::resolve_at(directory.path(), "openshell");
        assert_eq!(second.as_str(), id);
    }

    #[test]
    fn each_gateway_name_has_its_own_instance_identity() {
        let directory = tempfile::tempdir().unwrap();
        let west = GatewayInstanceId::resolve_at(directory.path(), "gateway-west");
        let east = GatewayInstanceId::resolve_at(directory.path(), "gateway-east");
        assert_ne!(west.as_str(), east.as_str());
    }

    #[test]
    fn an_unwritable_state_dir_uses_an_ephemeral_instance_identity() {
        let directory = tempfile::tempdir().unwrap();
        let blocker = directory.path().join("not-a-directory");
        std::fs::write(&blocker, b"x").unwrap();
        let first = GatewayInstanceId::resolve_at(&blocker.join("instances"), "openshell");
        let second = GatewayInstanceId::resolve_at(&blocker.join("instances"), "openshell");
        assert!(is_uuid(first.as_str()));
        assert!(is_uuid(second.as_str()));
        assert_ne!(first.as_str(), second.as_str());
    }

    #[test]
    fn a_corrupt_instance_identity_file_is_replaced() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("openshell.id"), b"not a label\n").unwrap();
        let recovered = GatewayInstanceId::resolve_at(directory.path(), "openshell");
        assert!(is_uuid(recovered.as_str()), "{}", recovered.as_str());
    }

    #[cfg(unix)]
    #[test]
    fn a_second_instance_lock_holder_uses_an_ephemeral_identity() {
        let directory = tempfile::tempdir().unwrap();
        let first = GatewayInstanceId::resolve_at(directory.path(), "openshell");
        let second = GatewayInstanceId::resolve_at(directory.path(), "openshell");
        assert_ne!(
            first.as_str(),
            second.as_str(),
            "a contended identity must not be shared"
        );
        // The loser must not have rewritten the persisted identity.
        let persisted = std::fs::read_to_string(directory.path().join("openshell.id")).unwrap();
        assert_eq!(persisted, first.as_str());
    }

    #[test]
    fn a_gateway_name_ending_in_lock_cannot_clobber_another_gateways_lock_or_identity() {
        let directory = tempfile::tempdir().unwrap();
        let first = GatewayInstanceId::resolve_at(directory.path(), "gateway");
        let first_id = first.as_str().to_string();
        let dot_lock = GatewayInstanceId::resolve_at(directory.path(), "gateway.lock");

        assert_ne!(
            dot_lock.as_str(),
            first_id,
            "a gateway named gateway.lock must not adopt gateway's identity"
        );
        // gateway's lock file must still be an empty lock, not a replaced
        // identity inode.
        assert_eq!(
            std::fs::read_to_string(directory.path().join("gateway.lock")).unwrap(),
            ""
        );
        // gateway's identity must survive the other gateway's startup.
        assert_eq!(
            std::fs::read_to_string(directory.path().join("gateway.id")).unwrap(),
            first_id
        );

        drop(first);
        let again = GatewayInstanceId::resolve_at(directory.path(), "gateway");
        assert_eq!(again.as_str(), first_id);
    }

    #[cfg(unix)]
    #[test]
    fn a_non_not_found_read_failure_does_not_rotate_the_identity() {
        let directory = tempfile::tempdir().unwrap();
        // A self-referential symlink makes read_to_string fail with ELOOP, not
        // NotFound, while a rename would still replace the link. The identity
        // must not be rewritten over the existing path.
        let identity_path = directory.path().join("openshell.id");
        std::os::unix::fs::symlink("openshell.id", &identity_path).unwrap();

        let resolved = GatewayInstanceId::resolve_at(directory.path(), "openshell");
        assert!(is_uuid(resolved.as_str()));
        assert_eq!(
            std::fs::read_link(&identity_path).unwrap(),
            Path::new("openshell.id"),
            "a failed read must not replace the existing path"
        );
    }

    #[test]
    fn a_free_form_gateway_name_stays_inside_the_directory() {
        assert_eq!(instance_file_stem("gateway-west"), "gateway-west");
        assert_eq!(instance_file_stem("a/b"), "a%2fb");
        assert_eq!(instance_file_stem(""), "default");
        let long = instance_file_stem(&"x".repeat(500));
        assert!(!long.contains('/'));
        // A bounded prefix plus a 16-hex-digit digest: 150 + 1 + 16 bytes.
        assert_eq!(long.len(), 167);
        assert!(long.starts_with(&"x".repeat(150)));
    }

    #[test]
    fn gateway_names_sharing_a_long_prefix_keep_distinct_identities() {
        let directory = tempfile::tempdir().unwrap();
        let prefix = "gateway-".repeat(40);
        let west_name = format!("{prefix}west");
        let east_name = format!("{prefix}east");
        assert_ne!(
            instance_file_stem(&west_name),
            instance_file_stem(&east_name)
        );

        // Sequential starts, not a concurrent lock race: after west exits and
        // releases its lock, east must not read west's persisted identity.
        let west = GatewayInstanceId::resolve_at(directory.path(), &west_name);
        let west_id = west.as_str().to_string();
        drop(west);
        let east = GatewayInstanceId::resolve_at(directory.path(), &east_name);
        assert_ne!(
            east.as_str(),
            west_id,
            "a gateway name sharing a long prefix must not adopt another name's identity"
        );
    }
}
