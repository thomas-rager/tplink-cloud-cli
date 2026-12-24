//! The stored session: one item holding the Kasa and Tapo tokens, plus a
//! second item for a login parked mid-MFA. By default the items live in the
//! OS keychain under `piekstra.tplc`; with `--session-file` /
//! `TPLC_SESSION_FILE` they live in one 0600 JSON file instead, so headless
//! automation does not need an unlocked desktop keyring.
//!
//! Keychain layout (service `piekstra.tplc`):
//!   `session`     → JSON [`TokenSet`]
//!   `mfa_pending` → JSON [`PendingLogin`] (only while a login is parked)
//!
//! Older builds used the unprefixed service `tplc`, first as eight
//! per-field items and later as the same two JSON items. Both layouts are
//! migrated on first use — the two-item one by
//! `CredentialStore::migrate_from` (read old → write new → delete old,
//! converging on repeated runs), the per-field one here, in the same order —
//! so a failure midway leaves the old layout intact and the next run retries.
//! File mode is a separate store and performs no keychain migration.
//!
//! [`Sessions`] talks to the store through the [`SecretItems`] seam:
//! `Backend` (OS keychain or file) in the binary, an in-memory store in the
//! tests, so the migration order is asserted without a keychain (an
//! ad-hoc-signed test binary reading a real item is a macOS prompt per run).
//!
//! No password is ever stored. `auth login` exchanges it for tokens and
//! forgets it.

use std::env;
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};

use pk_cli_auth::refresh_lock::RefreshLock;
use pk_cli_core::CliError;
use pk_cli_secrets::CredentialStore;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::api::client::TPLinkApi;
use crate::api::cloud_type::CloudType;
use crate::error::AppError;

pub const BIN: &str = "tplc";
/// Environment variable (and `--session-file` default) selecting the file-backed session store.
pub const SESSION_FILE_ENV: &str = "TPLC_SESSION_FILE";
/// The pre-spec keychain service name (read for migration only).
const LEGACY_SERVICE: &str = "tplc";
const SESSION_KEY: &str = "session";
const PENDING_KEY: &str = "mfa_pending";

/// Everything a logged-in invocation needs. Kasa is required; Tapo is
/// best-effort (a TP-Link account may have no Tapo devices).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenSet {
    pub token: String,
    pub refresh_token: Option<String>,
    pub username: String,
    pub regional_url: String,
    pub term_id: String,
    pub tapo_token: Option<String>,
    pub tapo_refresh_token: Option<String>,
    pub tapo_regional_url: Option<String>,
    /// The Tapo NBU app-server host (rooms live there), resolved per
    /// account via `getAppServiceUrl` and cached for a day like the app does.
    /// Additive: absent in blobs older builds wrote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tapo_app_server_url: Option<String>,
    /// Unix seconds after which `tapo_app_server_url` is re-resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tapo_app_server_expires_at: Option<u64>,
}

impl TokenSet {
    pub fn has_tapo(&self) -> bool {
        self.tapo_token.as_ref().is_some_and(|t| !t.is_empty())
    }

    /// Token and regional URL for one cloud; `NotAuthenticated` when the
    /// session never reached that cloud.
    pub fn cloud_access(&self, cloud: CloudType) -> Result<(String, String), AppError> {
        match cloud {
            CloudType::Kasa => Ok((self.token.clone(), self.regional_url.clone())),
            CloudType::Tapo => {
                let token = self
                    .tapo_token
                    .clone()
                    .filter(|t| !t.is_empty())
                    .ok_or(AppError::NotAuthenticated)?;
                let url = self
                    .tapo_regional_url
                    .clone()
                    .ok_or(AppError::NotAuthenticated)?;
                Ok((token, url))
            }
        }
    }
}

/// An in-flight login that stopped for an MFA code: the terminal id the code
/// was requested for must be reused, or the code is presented against a
/// session that never asked for one.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingLogin {
    pub username: String,
    pub term_id: String,
    /// The cloud waiting for a code.
    pub cloud: CloudType,
    /// Kasa tokens already obtained when Tapo is the one waiting.
    pub kasa_token: Option<String>,
    pub kasa_refresh_token: Option<String>,
    pub kasa_regional_url: Option<String>,
}

/// The per-field layout the oldest builds wrote, named once: the migration
/// reads exactly these keys and deletes exactly these keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegacyKey {
    Token,
    RefreshToken,
    Username,
    RegionalUrl,
    TermId,
    TapoToken,
    TapoRefreshToken,
    TapoRegionalUrl,
}

impl LegacyKey {
    const ALL: [LegacyKey; 8] = [
        LegacyKey::Token,
        LegacyKey::RefreshToken,
        LegacyKey::Username,
        LegacyKey::RegionalUrl,
        LegacyKey::TermId,
        LegacyKey::TapoToken,
        LegacyKey::TapoRefreshToken,
        LegacyKey::TapoRegionalUrl,
    ];

    fn name(self) -> &'static str {
        match self {
            LegacyKey::Token => "token",
            LegacyKey::RefreshToken => "refresh_token",
            LegacyKey::Username => "username",
            LegacyKey::RegionalUrl => "regional_url",
            LegacyKey::TermId => "term_id",
            LegacyKey::TapoToken => "tapo_token",
            LegacyKey::TapoRefreshToken => "tapo_refresh_token",
            LegacyKey::TapoRegionalUrl => "tapo_regional_url",
        }
    }
}

/// The legacy per-field items as read, before any interpretation.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LegacyFields {
    pub token: Option<String>,
    pub refresh_token: Option<String>,
    pub username: Option<String>,
    pub regional_url: Option<String>,
    pub term_id: Option<String>,
    pub tapo_token: Option<String>,
    pub tapo_refresh_token: Option<String>,
    pub tapo_regional_url: Option<String>,
}

/// Pure mapping from the legacy items to a session. `None` when there was
/// no session at all (no token); required-but-missing companions fall back
/// to empty strings, as the old reader did, so a partial legacy write still
/// yields a session that `login` can replace.
pub fn migrate(fields: LegacyFields) -> Option<TokenSet> {
    let token = fields.token?;
    Some(TokenSet {
        token,
        refresh_token: fields.refresh_token,
        username: fields.username.unwrap_or_default(),
        regional_url: fields.regional_url.unwrap_or_default(),
        term_id: fields.term_id.unwrap_or_default(),
        tapo_token: fields.tapo_token,
        tapo_refresh_token: fields.tapo_refresh_token,
        tapo_regional_url: fields.tapo_regional_url,
        tapo_app_server_url: None,
        tapo_app_server_expires_at: None,
    })
}

/// What this module needs from a keychain service: string items (the
/// per-field legacy layout), typed JSON items (the session, the parked
/// login), and the family's item migration. `CredentialStore` implements it
/// by delegation; tests implement it in memory.
pub trait SecretItems {
    fn service(&self) -> &str;
    /// A raw string item, `None` when absent.
    fn get(&self, key: &str) -> Result<Option<String>, CliError>;
    /// A typed JSON item; a present-but-unparseable item is an error.
    fn get_json<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, CliError>;
    fn set_json<T: Serialize>(&self, key: &str, value: &T) -> Result<(), CliError>;
    /// `true` if something was removed.
    fn delete(&self, key: &str) -> Result<bool, CliError>;
    /// Per `(old, new)` pair: read from `legacy`, write here if absent,
    /// delete from `legacy`. Returns how many were copied.
    fn migrate_from(&self, legacy: &Self, keys: &[(&str, &str)]) -> Result<usize, CliError>;
}

impl SecretItems for CredentialStore {
    fn service(&self) -> &str {
        CredentialStore::service(self)
    }
    fn get(&self, key: &str) -> Result<Option<String>, CliError> {
        Ok(CredentialStore::get(self, key)?.map(|s| s.expose().to_string()))
    }
    fn get_json<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, CliError> {
        CredentialStore::get_json(self, key)
    }
    fn set_json<T: Serialize>(&self, key: &str, value: &T) -> Result<(), CliError> {
        CredentialStore::set_json(self, key, value)
    }
    fn delete(&self, key: &str) -> Result<bool, CliError> {
        CredentialStore::delete(self, key)
    }
    fn migrate_from(&self, legacy: &Self, keys: &[(&str, &str)]) -> Result<usize, CliError> {
        CredentialStore::migrate_from(self, legacy, keys)
    }
}

/// Optional file-backed item store (`--session-file` / `TPLC_SESSION_FILE`):
/// one 0600 JSON object holding the same `session` / `mfa_pending` items as
/// the OS keychain. No keyring/D-Bus is touched in this mode, so a headless
/// background job does not need an unlocked desktop keyring. The file is
/// checked to be a regular, non-symlink file with no group/other access;
/// writes are atomic (0600 temp file in the same directory, then rename).
pub struct FileStore {
    path: PathBuf,
}

impl FileStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    fn read_map(&self) -> Result<serde_json::Map<String, serde_json::Value>, CliError> {
        match fs::symlink_metadata(&self.path) {
            Ok(md) => {
                if md.file_type().is_symlink() {
                    return Err(CliError::Other(format!(
                        "session file {} is a symlink; refusing to use it",
                        self.path.display()
                    )));
                }
                if !md.file_type().is_file() {
                    return Err(CliError::Other(format!(
                        "session file {} is not a regular file",
                        self.path.display()
                    )));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = md.permissions().mode() & 0o777;
                    if mode & 0o077 != 0 {
                        return Err(CliError::Other(format!(
                            "session file {} has permissions {:04o}; expected 0600",
                            self.path.display(),
                            mode
                        )));
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(serde_json::Map::new());
            }
            Err(e) => {
                return Err(CliError::Other(format!(
                    "reading session file {}: {e}",
                    self.path.display()
                )));
            }
        }
        let bytes = fs::read(&self.path).map_err(|e| {
            CliError::Other(format!(
                "reading session file {}: {e}",
                self.path.display()
            ))
        })?;
        if bytes.iter().all(u8::is_ascii_whitespace) {
            return Ok(serde_json::Map::new());
        }
        let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
            CliError::Other(format!(
                "session file {} is not valid JSON: {e}",
                self.path.display()
            ))
        })?;
        value.as_object().cloned().ok_or_else(|| {
            CliError::Other(format!(
                "session file {} must contain a JSON object",
                self.path.display()
            ))
        })
    }

    fn write_map(&self, map: &serde_json::Map<String, serde_json::Value>) -> Result<(), CliError> {
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf);
        if let Some(parent) = &parent {
            fs::create_dir_all(parent).map_err(|e| {
                CliError::Other(format!(
                    "creating session file directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        let file_name = self.path.file_name().ok_or_else(|| {
            CliError::Other(format!(
                "session file path {} has no file name",
                self.path.display()
            ))
        })?;
        let mut tmp_name = std::ffi::OsString::from(".");
        tmp_name.push(file_name);
        tmp_name.push(format!(".tmp-{}", uuid::Uuid::new_v4()));
        let tmp = parent
            .as_deref()
            .unwrap_or_else(|| Path::new("."))
            .join(tmp_name);
        let bytes = serde_json::to_vec_pretty(map)
            .map_err(|e| CliError::Other(format!("encoding session file: {e}")))?;
        let result = (|| -> Result<(), CliError> {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp).map_err(|e| {
                CliError::Other(format!(
                    "creating temporary session file {}: {e}",
                    tmp.display()
                ))
            })?;
            f.write_all(&bytes).map_err(|e| {
                CliError::Other(format!(
                    "writing session file {}: {e}",
                    self.path.display()
                ))
            })?;
            f.write_all(b"\n").map_err(|e| {
                CliError::Other(format!(
                    "writing session file {}: {e}",
                    self.path.display()
                ))
            })?;
            f.sync_all().map_err(|e| {
                CliError::Other(format!(
                    "syncing session file {}: {e}",
                    self.path.display()
                ))
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600)).map_err(|e| {
                    CliError::Other(format!("setting permissions on session file: {e}"))
                })?;
            }
            fs::rename(&tmp, &self.path).map_err(|e| {
                CliError::Other(format!(
                    "replacing session file {}: {e}",
                    self.path.display()
                ))
            })?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    fn get_item(&self, key: &str) -> Result<Option<String>, CliError> {
        let map = self.read_map()?;
        Ok(map.get(key).map(|v| match v {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        }))
    }

    fn get_json_item<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, CliError> {
        let map = self.read_map()?;
        let Some(value) = map.get(key) else {
            return Ok(None);
        };
        serde_json::from_value(value.clone())
            .map(Some)
            .map_err(|e| {
                CliError::Other(format!(
                    "session file {} item `{key}` unreadable: {e}",
                    self.path.display()
                ))
            })
    }

    fn set_json_item<T: Serialize>(&self, key: &str, value: &T) -> Result<(), CliError> {
        let mut map = self.read_map()?;
        let value = serde_json::to_value(value)
            .map_err(|e| CliError::Other(format!("encoding session file item `{key}`: {e}")))?;
        map.insert(key.to_string(), value);
        self.write_map(&map)
    }

    fn delete_item(&self, key: &str) -> Result<bool, CliError> {
        let mut map = self.read_map()?;
        let removed = map.remove(key).is_some();
        if !removed {
            return Ok(false);
        }
        if map.is_empty() {
            match fs::remove_file(&self.path) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
                Err(e) => Err(CliError::Other(format!(
                    "removing session file {}: {e}",
                    self.path.display()
                ))),
            }
        } else {
            self.write_map(&map)?;
            Ok(true)
        }
    }
}

/// The store chosen at startup: OS keychain (default), the `--session-file`
/// / `TPLC_SESSION_FILE` file store, or an empty legacy store for file mode
/// (no keychain legacy migration applies there).
pub enum Backend {
    Keyring(CredentialStore),
    File(FileStore),
    Empty,
}

impl SecretItems for Backend {
    fn service(&self) -> &str {
        match self {
            Backend::Keyring(s) => SecretItems::service(s),
            Backend::File(s) => s.path.to_str().unwrap_or("session-file"),
            Backend::Empty => "",
        }
    }
    fn get(&self, key: &str) -> Result<Option<String>, CliError> {
        match self {
            Backend::Keyring(s) => SecretItems::get(s, key),
            Backend::File(s) => s.get_item(key),
            Backend::Empty => Ok(None),
        }
    }
    fn get_json<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, CliError> {
        match self {
            Backend::Keyring(s) => SecretItems::get_json(s, key),
            Backend::File(s) => s.get_json_item(key),
            Backend::Empty => Ok(None),
        }
    }
    fn set_json<T: Serialize>(&self, key: &str, value: &T) -> Result<(), CliError> {
        match self {
            Backend::Keyring(s) => SecretItems::set_json(s, key, value),
            Backend::File(s) => s.set_json_item(key, value),
            Backend::Empty => Ok(()),
        }
    }
    fn delete(&self, key: &str) -> Result<bool, CliError> {
        match self {
            Backend::Keyring(s) => SecretItems::delete(s, key),
            Backend::File(s) => s.delete_item(key),
            Backend::Empty => Ok(false),
        }
    }
    fn migrate_from(&self, legacy: &Self, keys: &[(&str, &str)]) -> Result<usize, CliError> {
        match (self, legacy) {
            (Backend::Keyring(store), Backend::Keyring(legacy)) => {
                SecretItems::migrate_from(store, legacy, keys)
            }
            _ => Ok(0),
        }
    }
}

/// The session store: the family service plus the legacy one it migrates
/// from. `Sessions::new()` selects the file store when `TPLC_SESSION_FILE` is
/// set and the OS keychain otherwise; `with_stores` is the seam.
pub struct Sessions<S: SecretItems = Backend> {
    store: S,
    legacy: S,
    /// A renewal lock of its own, for a test; `None` is the one every `tplc` process shares.
    lock_at: Option<PathBuf>,
}

impl Default for Sessions {
    fn default() -> Self {
        Self::new()
    }
}

impl Sessions<Backend> {
    /// The real thing: the file store if `--session-file`/`TPLC_SESSION_FILE`
    /// is set, otherwise the OS keychain (`piekstra.tplc`, migrating from `tplc`).
    pub fn new() -> Self {
        let path = env::var_os(SESSION_FILE_ENV)
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty());
        Self::with_session_file(path)
    }

    /// Use a file session store at `path`, or the OS keychain when `None`.
    /// An empty path is treated as `None`.
    pub fn with_session_file(path: Option<PathBuf>) -> Self {
        match path.filter(|p| !p.as_os_str().is_empty()) {
            Some(path) => Sessions::with_stores(
                Backend::File(FileStore::new(path)),
                Backend::Empty,
            ),
            None => Sessions::with_stores(
                Backend::Keyring(CredentialStore::for_binary(BIN)),
                Backend::Keyring(CredentialStore::new(LEGACY_SERVICE)),
            ),
        }
    }

    /// True when the session items live in a file instead of the OS keychain.
    pub fn is_file_store(&self) -> bool {
        matches!(self.store, Backend::File(_))
    }
}

impl<S: SecretItems> Sessions<S> {
    pub fn with_stores(store: S, legacy: S) -> Self {
        Sessions {
            store,
            legacy,
            lock_at: None,
        }
    }

    /// Renew under the lock at `path`, for a test that must not touch the real home.
    pub fn with_lock_at(mut self, path: impl Into<PathBuf>) -> Self {
        self.lock_at = Some(path.into());
        self
    }

    /// What every process renewing this session contends on: a server, a stdio client and a
    /// terminal can all hold a token that has just expired.
    fn renewal_lock(&self) -> Result<RefreshLock, CliError> {
        match &self.lock_at {
            Some(path) => Ok(RefreshLock::at(path)),
            None => RefreshLock::for_binary(BIN),
        }
    }

    /// The family item as it is, for `tplc mcp`: no legacy layout is moved, because a tool
    /// never creates a keychain item. A session still in a legacy layout reads as none, and
    /// the next `tplc` command in a terminal moves it.
    pub fn stored(&self) -> Result<Option<TokenSet>, CliError> {
        self.store.get_json(SESSION_KEY)
    }

    /// Cache the Tapo app-server URL in the session as it is now, under the lock a renewal holds.
    /// A copy read earlier could carry a refresh token TP-Link has since retired, or a session
    /// `auth logout` has since removed, so only these two fields come from this process.
    pub fn remember_app_server(&self, url: &str, expires_at: u64) -> Result<(), CliError> {
        self.renewal_lock()?.renew(
            || {
                self.stored()?
                    .ok_or_else(|| AppError::NotAuthenticated.into())
            },
            |_| true,
            |mut latest| {
                latest.tapo_app_server_url = Some(url.to_string());
                latest.tapo_app_server_expires_at = Some(expires_at);
                self.store(&latest)?;
                Ok(latest)
            },
        )?;
        Ok(())
    }

    /// Remove the bearer token of `tplc mcp --http`. `auth logout --forget` does this, so
    /// forgetting a CLI leaves nothing behind.
    pub fn forget_connector_token(&self) -> Result<bool, CliError> {
        self.store.delete(pk_cli_mcp::HTTP_TOKEN_ACCOUNT)
    }

    /// The keychain service name sessions live under (`piekstra.tplc`).
    pub fn service(&self) -> &str {
        self.store.service()
    }

    /// The two-item legacy layout, moved to the family service. Converges:
    /// once nothing is left under `tplc`, this is two no-entry lookups.
    fn migrate_service(&self) -> Result<(), CliError> {
        self.store.migrate_from(
            &self.legacy,
            &[(SESSION_KEY, SESSION_KEY), (PENDING_KEY, PENDING_KEY)],
        )?;
        Ok(())
    }

    pub fn store(&self, tokens: &TokenSet) -> Result<(), CliError> {
        self.store.set_json(SESSION_KEY, tokens)
    }

    /// The stored session, migrating any legacy layout on the way. Order:
    /// move the legacy two-item layout, read the family item, and only if
    /// that is absent read the per-field legacy items, write them as one
    /// item, then delete them. A present-but-unparseable item is an error
    /// (from `get_json`), not "never logged in": one blob carries everything,
    /// so a swallowed parse failure would read as an unexplained logout.
    pub fn load(&self) -> Result<Option<TokenSet>, CliError> {
        self.migrate_service()?;
        if let Some(tokens) = self.store.get_json::<TokenSet>(SESSION_KEY)? {
            return Ok(Some(tokens));
        }
        let Some(tokens) = migrate(self.read_legacy_fields()?) else {
            return Ok(None);
        };
        self.store(&tokens)?;
        self.delete_legacy_fields()?;
        Ok(Some(tokens))
    }

    fn read_legacy_fields(&self) -> Result<LegacyFields, CliError> {
        let mut f = LegacyFields::default();
        for key in LegacyKey::ALL {
            let v = self.legacy.get(key.name())?;
            match key {
                LegacyKey::Token => f.token = v,
                LegacyKey::RefreshToken => f.refresh_token = v,
                LegacyKey::Username => f.username = v,
                LegacyKey::RegionalUrl => f.regional_url = v,
                LegacyKey::TermId => f.term_id = v,
                LegacyKey::TapoToken => f.tapo_token = v,
                LegacyKey::TapoRefreshToken => f.tapo_refresh_token = v,
                LegacyKey::TapoRegionalUrl => f.tapo_regional_url = v,
            }
        }
        Ok(f)
    }

    fn delete_legacy_fields(&self) -> Result<(), CliError> {
        for key in LegacyKey::ALL {
            self.legacy.delete(key.name())?;
        }
        Ok(())
    }

    /// Remove the session and any parked login, under both service names.
    pub fn clear(&self) -> Result<(), CliError> {
        self.store.delete(SESSION_KEY)?;
        self.store.delete(PENDING_KEY)?;
        self.legacy.delete(SESSION_KEY)?;
        self.legacy.delete(PENDING_KEY)?;
        self.delete_legacy_fields()
    }

    pub fn store_pending(&self, p: &PendingLogin) -> Result<(), CliError> {
        self.store.set_json(PENDING_KEY, p)
    }

    /// A parked login, if any (moved from the legacy service on read).
    pub fn pending(&self) -> Result<Option<PendingLogin>, CliError> {
        self.migrate_service()?;
        self.store.get_json(PENDING_KEY)
    }

    pub fn clear_pending(&self) -> Result<(), CliError> {
        self.store.delete(PENDING_KEY)?;
        self.legacy.delete(PENDING_KEY)?;
        Ok(())
    }
}

/// Refresh one cloud's token with its refresh token and persist the result.
/// `TokenExpired` (exit 3) when the refresh token itself has lapsed.
///
/// TP-Link can answer with a new refresh token and retire the old one, and a server and a
/// terminal share this session, so this runs under [`RefreshLock`]: the session is read again
/// there, and when the access token no longer is the one just refused, another process renewed
/// while this one waited and its tokens are the answer. The session is written once before the
/// grant, so a keychain that refuses writes fails before a refresh token is spent.
pub async fn refresh<S: SecretItems>(
    sessions: &Sessions<S>,
    tokens: &mut TokenSet,
    cloud: CloudType,
    verbose: bool,
) -> Result<(), CliError> {
    let refused = access_token(tokens, cloud);
    *tokens = sessions.renewal_lock()?.renew(
        || {
            sessions
                .stored()?
                .ok_or_else(|| AppError::NotAuthenticated.into())
        },
        |latest| access_token(latest, cloud) == refused,
        |latest| {
            sessions.store(&latest)?;
            let renewed = grant(latest, cloud, verbose)?;
            sessions.store(&renewed)?;
            Ok(renewed)
        },
    )?;
    Ok(())
}

fn access_token(tokens: &TokenSet, cloud: CloudType) -> Option<&str> {
    match cloud {
        CloudType::Kasa => Some(tokens.token.as_str()),
        CloudType::Tapo => tokens.tapo_token.as_deref(),
    }
}

/// `tokens` with one cloud's refresh answer in it. An answer with no new refresh token leaves
/// the old one in place, since TP-Link only sometimes sends one.
///
/// The lock is held on the caller's thread, which may be the only one a runtime has, so the
/// POST runs on a thread and a runtime of its own.
fn grant(mut tokens: TokenSet, cloud: CloudType, verbose: bool) -> Result<TokenSet, CliError> {
    let (refresh_token, regional_url) = match cloud {
        CloudType::Kasa => (
            tokens.refresh_token.clone(),
            Some(tokens.regional_url.clone()),
        ),
        CloudType::Tapo => (
            tokens.tapo_refresh_token.clone(),
            tokens.tapo_regional_url.clone(),
        ),
    };
    let (Some(refresh_token), Some(regional_url)) = (refresh_token, regional_url) else {
        return Err(AppError::TokenExpired {
            message: format!(
                "{cloud} session expired and no refresh token is stored; run `tplc auth login`"
            ),
            error_code: None,
        }
        .into());
    };
    let term_id = tokens.term_id.clone();
    let result = std::thread::scope(|scope| {
        scope
            .spawn(move || -> Result<_, AppError> {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                let api = TPLinkApi::new(Some(regional_url), verbose, Some(term_id), cloud)?;
                runtime.block_on(api.refresh_token(&refresh_token))
            })
            .join()
            .map_err(|_| CliError::Other("the token refresh thread panicked".into()))
    })??;
    match cloud {
        CloudType::Kasa => {
            tokens.token = result.token;
            tokens.refresh_token = result.refresh_token.or(tokens.refresh_token);
            tokens.regional_url = result.regional_url;
        }
        CloudType::Tapo => {
            tokens.tapo_token = Some(result.token);
            tokens.tapo_refresh_token = result.refresh_token.or(tokens.tapo_refresh_token);
            tokens.tapo_regional_url = Some(result.regional_url);
        }
    }
    Ok(tokens)
}

/// The one policy for calling a cloud with a stored token: run `op` with the
/// current tokens; if it fails with `TokenExpired`, refresh that cloud's
/// token **once** (persisting it) and run `op` once more with the new
/// tokens. Any other error, and a second `TokenExpired`, are returned as
/// they are; a failed refresh reports the refresh's own error (exit 3) so
/// the user is sent to `auth login` rather than to a retry. Never loops.
///
/// `op` builds its request from the `TokenSet` it is handed (cloning the
/// token/URL it needs into the future), so the retry sees the refreshed
/// values without the caller threading them through.
pub async fn with_refresh<S: SecretItems, T, F, Fut>(
    sessions: &Sessions<S>,
    tokens: &mut TokenSet,
    cloud: CloudType,
    verbose: bool,
    op: F,
) -> Result<T, CliError>
where
    F: Fn(&TokenSet) -> Fut,
    Fut: Future<Output = Result<T, AppError>>,
{
    match op(tokens).await {
        Err(AppError::TokenExpired { .. }) => {
            refresh(sessions, tokens, cloud, verbose).await?;
            op(tokens).await.map_err(Into::into)
        }
        other => other.map_err(Into::into),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    fn tokens(token: &str) -> TokenSet {
        TokenSet {
            token: token.into(),
            refresh_token: None,
            username: "user@example.com".into(),
            regional_url: "https://n-use1-wap.tplinkcloud.com".into(),
            term_id: "00000000-0000-4000-8000-000000000000".into(),
            tapo_token: None,
            tapo_refresh_token: None,
            tapo_regional_url: None,
            tapo_app_server_url: None,
            tapo_app_server_expires_at: None,
        }
    }

    #[test]
    fn migrate_maps_every_legacy_field() {
        let f = LegacyFields {
            token: Some("kasa-token".into()),
            refresh_token: Some("kasa-refresh".into()),
            username: Some("user@example.com".into()),
            regional_url: Some("https://n-use1-wap.tplinkcloud.com".into()),
            term_id: Some("00000000-0000-4000-8000-000000000000".into()),
            tapo_token: Some("tapo-token".into()),
            tapo_refresh_token: Some("tapo-refresh".into()),
            tapo_regional_url: Some("https://n-use1-wap-gw.tplinkcloud.com".into()),
        };
        let t = migrate(f).expect("a token means a session");
        assert_eq!(t.token, "kasa-token");
        assert_eq!(t.refresh_token.as_deref(), Some("kasa-refresh"));
        assert_eq!(t.username, "user@example.com");
        assert_eq!(t.regional_url, "https://n-use1-wap.tplinkcloud.com");
        assert_eq!(t.term_id, "00000000-0000-4000-8000-000000000000");
        assert_eq!(t.tapo_token.as_deref(), Some("tapo-token"));
        assert_eq!(t.tapo_refresh_token.as_deref(), Some("tapo-refresh"));
        assert_eq!(
            t.tapo_regional_url.as_deref(),
            Some("https://n-use1-wap-gw.tplinkcloud.com")
        );
    }

    #[test]
    fn migrate_tolerates_absent_optionals_and_needs_a_token() {
        let f = LegacyFields {
            token: Some("kasa-token".into()),
            ..Default::default()
        };
        let t = migrate(f).unwrap();
        assert!(t.refresh_token.is_none() && t.tapo_token.is_none());
        assert_eq!(t.username, "");
        assert!(migrate(LegacyFields::default()).is_none());
    }

    #[test]
    fn legacy_key_names_are_the_ones_older_builds_wrote() {
        let names: Vec<&str> = LegacyKey::ALL.iter().map(|k| k.name()).collect();
        assert_eq!(
            names,
            [
                "token",
                "refresh_token",
                "username",
                "regional_url",
                "term_id",
                "tapo_token",
                "tapo_refresh_token",
                "tapo_regional_url"
            ]
        );
    }

    #[test]
    fn session_blob_round_trips() {
        let mut t = tokens("k");
        t.tapo_token = Some("tt".into());
        let blob = serde_json::to_string(&t).unwrap();
        let back: TokenSet = serde_json::from_str(&blob).unwrap();
        assert_eq!(back.token, "k");
        assert_eq!(back.tapo_token.as_deref(), Some("tt"));
        assert!(serde_json::from_str::<TokenSet>("{not json").is_err());
        // A blob written before the NBU cache fields existed still reads.
        let old = r#"{"token":"k","refresh_token":null,"username":"u","regional_url":"r","term_id":"t","tapo_token":null,"tapo_refresh_token":null,"tapo_regional_url":null}"#;
        let back: TokenSet = serde_json::from_str(old).unwrap();
        assert!(back.tapo_app_server_url.is_none());
    }

    /// The parked-login blob older builds wrote spelled the cloud as a bare
    /// lowercase string; `CloudType`'s serde form must keep reading it.
    #[test]
    fn pending_blob_reads_the_legacy_cloud_spelling() {
        let blob = r#"{"username":"u@example.com","term_id":"t","cloud":"tapo","kasa_token":"k","kasa_refresh_token":null,"kasa_regional_url":"https://example.com"}"#;
        let p: PendingLogin = serde_json::from_str(blob).unwrap();
        assert_eq!(p.cloud, CloudType::Tapo);
        assert_eq!(p.kasa_token.as_deref(), Some("k"));
    }

    #[test]
    fn service_name_follows_the_family_convention() {
        assert_eq!(Sessions::new().service(), "piekstra.tplc");
    }

    #[test]
    fn file_session_store_round_trips_without_keyring() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join("session.json");
        let sessions = Sessions::with_session_file(Some(path.clone()));
        assert!(sessions.is_file_store());
        assert_eq!(sessions.service(), path.to_str().unwrap());
        assert!(sessions.load().unwrap().is_none());

        let t = tokens("file-token");
        sessions.store(&t).unwrap();
        assert_eq!(sessions.load().unwrap().unwrap().token, "file-token");
        assert!(!sessions.forget_connector_token().unwrap());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        sessions.clear().unwrap();
        assert!(!path.exists());
        assert!(!Sessions::with_session_file(None).is_file_store());
    }

    #[cfg(unix)]
    #[test]
    fn file_session_store_refuses_unsafe_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session.json");
        std::fs::write(&path, "{}").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let err = Sessions::with_session_file(Some(path))
            .load()
            .unwrap_err();
        assert!(err.to_string().contains("expected 0600"), "{err}");
    }

    #[test]
    fn cloud_access_needs_a_tapo_session_for_tapo() {
        let t = tokens("k");
        assert!(t.cloud_access(CloudType::Kasa).is_ok());
        assert!(matches!(
            t.cloud_access(CloudType::Tapo),
            Err(AppError::NotAuthenticated)
        ));
        assert!(!t.has_tapo());
    }

    // ---- the migration order, against an in-memory keychain ----

    /// An in-memory keychain service. `fail_writes` simulates a write that
    /// errors, for the "a failure midway leaves the old layout" rail.
    struct MemStore {
        service: String,
        items: RefCell<HashMap<String, String>>,
        fail_writes: Cell<bool>,
    }

    impl MemStore {
        fn new(service: &str) -> Self {
            MemStore {
                service: service.into(),
                items: RefCell::new(HashMap::new()),
                fail_writes: Cell::new(false),
            }
        }
        fn with(self, key: &str, value: &str) -> Self {
            self.items.borrow_mut().insert(key.into(), value.into());
            self
        }
        fn keys(&self) -> Vec<String> {
            let mut k: Vec<String> = self.items.borrow().keys().cloned().collect();
            k.sort();
            k
        }
        fn raw(&self, key: &str) -> Option<String> {
            self.items.borrow().get(key).cloned()
        }
    }

    impl SecretItems for MemStore {
        fn service(&self) -> &str {
            &self.service
        }
        fn get(&self, key: &str) -> Result<Option<String>, CliError> {
            Ok(self.raw(key))
        }
        fn get_json<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, CliError> {
            self.raw(key)
                .map(|s| {
                    serde_json::from_str(&s)
                        .map_err(|e| CliError::Keychain(format!("item `{key}` unreadable: {e}")))
                })
                .transpose()
        }
        fn set_json<T: Serialize>(&self, key: &str, value: &T) -> Result<(), CliError> {
            if self.fail_writes.get() {
                return Err(CliError::Keychain("simulated write failure".into()));
            }
            let s = serde_json::to_string(value).unwrap();
            self.items.borrow_mut().insert(key.into(), s);
            Ok(())
        }
        fn delete(&self, key: &str) -> Result<bool, CliError> {
            Ok(self.items.borrow_mut().remove(key).is_some())
        }
        fn migrate_from(&self, legacy: &Self, keys: &[(&str, &str)]) -> Result<usize, CliError> {
            // The shared order: read old → write new if absent → delete old.
            let mut moved = 0;
            for (old, new) in keys {
                let Some(v) = legacy.raw(old) else { continue };
                if self.raw(new).is_none() {
                    if self.fail_writes.get() {
                        return Err(CliError::Keychain("simulated write failure".into()));
                    }
                    self.items.borrow_mut().insert((*new).into(), v);
                    moved += 1;
                }
                legacy.delete(old)?;
            }
            Ok(moved)
        }
    }

    fn blob(token: &str) -> String {
        serde_json::to_string(&tokens(token)).unwrap()
    }

    #[test]
    fn a_family_item_wins_over_every_legacy_layout() {
        let store = MemStore::new("piekstra.tplc").with(SESSION_KEY, &blob("new"));
        let legacy = MemStore::new("tplc")
            .with(SESSION_KEY, &blob("old-json"))
            .with("token", "old-field");
        let s = Sessions::with_stores(store, legacy);
        assert_eq!(s.load().unwrap().unwrap().token, "new");
        // The legacy JSON item is retired; the per-field items were never read.
        assert!(s.legacy.raw(SESSION_KEY).is_none());
        assert_eq!(s.legacy.keys(), ["token"]);
        assert_eq!(s.store.keys(), [SESSION_KEY]);
    }

    #[test]
    fn a_legacy_json_item_is_moved_then_retired() {
        let s = Sessions::with_stores(
            MemStore::new("piekstra.tplc"),
            MemStore::new("tplc").with(SESSION_KEY, &blob("moved")),
        );
        assert_eq!(s.load().unwrap().unwrap().token, "moved");
        assert_eq!(s.store.keys(), [SESSION_KEY]);
        assert!(s.legacy.keys().is_empty());
        // Converges: a second load reads the family item only.
        assert_eq!(s.load().unwrap().unwrap().token, "moved");
    }

    #[test]
    fn per_field_legacy_items_are_written_as_one_item_before_they_are_deleted() {
        let legacy = MemStore::new("tplc")
            .with("token", "kasa-token")
            .with("refresh_token", "kasa-refresh")
            .with("username", "user@example.com")
            .with("regional_url", "https://n-use1-wap.tplinkcloud.com")
            .with("term_id", "t")
            .with("tapo_token", "tapo-token")
            .with("tapo_refresh_token", "tapo-refresh")
            .with("tapo_regional_url", "https://n-use1-wap-gw.tplinkcloud.com");
        let s = Sessions::with_stores(MemStore::new("piekstra.tplc"), legacy);
        let t = s.load().unwrap().expect("eight items are a session");
        assert_eq!(t.token, "kasa-token");
        assert_eq!(t.tapo_token.as_deref(), Some("tapo-token"));
        assert_eq!(s.store.keys(), [SESSION_KEY], "one item, not eight");
        assert!(s.legacy.keys().is_empty(), "the eight are gone");
        let stored: TokenSet = s.store.get_json(SESSION_KEY).unwrap().unwrap();
        assert_eq!(stored.username, "user@example.com");
    }

    #[test]
    fn a_failed_write_leaves_the_legacy_layout_intact() {
        let store = MemStore::new("piekstra.tplc");
        store.fail_writes.set(true);
        let legacy = MemStore::new("tplc")
            .with("token", "kasa-token")
            .with("username", "user@example.com");
        let s = Sessions::with_stores(store, legacy);
        assert!(s.load().is_err());
        assert_eq!(s.legacy.keys(), ["token", "username"], "nothing deleted");
        assert!(s.store.keys().is_empty());
        // The next run, with a working keychain, completes the migration.
        s.store.fail_writes.set(false);
        assert_eq!(s.load().unwrap().unwrap().token, "kasa-token");
        assert!(s.legacy.keys().is_empty());
    }

    #[test]
    fn a_failed_service_move_leaves_the_legacy_item_for_the_next_run() {
        let store = MemStore::new("piekstra.tplc");
        store.fail_writes.set(true);
        let legacy = MemStore::new("tplc").with(SESSION_KEY, &blob("old"));
        let s = Sessions::with_stores(store, legacy);
        assert!(s.load().is_err());
        assert_eq!(s.legacy.raw(SESSION_KEY), Some(blob("old")));
    }

    #[test]
    fn no_session_anywhere_is_none_not_an_error() {
        let s = Sessions::with_stores(MemStore::new("piekstra.tplc"), MemStore::new("tplc"));
        assert!(s.load().unwrap().is_none());
        assert!(s.pending().unwrap().is_none());
    }

    #[test]
    fn an_unreadable_family_item_is_an_error_not_a_logout() {
        let s = Sessions::with_stores(
            MemStore::new("piekstra.tplc").with(SESSION_KEY, "{not json"),
            MemStore::new("tplc").with(SESSION_KEY, &blob("old")),
        );
        let err = s.load().unwrap_err();
        assert!(matches!(err, CliError::Keychain(_)), "{err}");
    }

    #[test]
    fn clear_empties_both_services() {
        let s = Sessions::with_stores(
            MemStore::new("piekstra.tplc")
                .with(SESSION_KEY, &blob("new"))
                .with(PENDING_KEY, "{}"),
            MemStore::new("tplc")
                .with(SESSION_KEY, &blob("old"))
                .with("token", "x")
                .with("tapo_token", "y"),
        );
        s.clear().unwrap();
        assert!(s.store.keys().is_empty());
        assert!(s.legacy.keys().is_empty());
    }

    #[test]
    fn a_parked_login_moves_with_the_session() {
        let park = PendingLogin {
            username: "user@example.com".into(),
            term_id: "t".into(),
            cloud: CloudType::Kasa,
            kasa_token: None,
            kasa_refresh_token: None,
            kasa_regional_url: None,
        };
        let s = Sessions::with_stores(
            MemStore::new("piekstra.tplc"),
            MemStore::new("tplc").with(PENDING_KEY, &serde_json::to_string(&park).unwrap()),
        );
        assert_eq!(s.pending().unwrap().unwrap().cloud, CloudType::Kasa);
        assert_eq!(s.store.keys(), [PENDING_KEY]);
        assert!(s.legacy.keys().is_empty());
        s.clear_pending().unwrap();
        assert!(s.pending().unwrap().is_none());
    }

    // ---- the refresh-once policy (no network: the refresh path stops at
    //      "no refresh token stored" before any request) ----

    fn block_on<T>(f: impl Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    /// A renewal lock in a directory of its own, never the real home. It goes with the directory.
    fn sessions_with(store: MemStore) -> (Sessions<MemStore>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("token-refresh.lock");
        (
            Sessions::with_stores(store, MemStore::new("tplc")).with_lock_at(lock),
            dir,
        )
    }

    /// `rooms` read its copy before a renewal in another process stored a new token.
    #[test]
    fn remembering_the_app_server_keeps_the_session_as_it_is_now() {
        let (sessions, _dir) =
            sessions_with(MemStore::new("piekstra.tplc").with(SESSION_KEY, &blob("renewed")));
        sessions
            .remember_app_server("https://app-server.example.com", 1_700_000_000)
            .unwrap();
        let stored = sessions.stored().unwrap().unwrap();
        assert_eq!(stored.token, "renewed");
        assert_eq!(
            stored.tapo_app_server_url.as_deref(),
            Some("https://app-server.example.com")
        );
        assert_eq!(stored.tapo_app_server_expires_at, Some(1_700_000_000));
    }

    /// `auth logout` ran in between: the session stays gone.
    #[test]
    fn remembering_the_app_server_after_a_logout_stores_nothing() {
        let (sessions, _dir) = sessions_with(MemStore::new("piekstra.tplc"));
        assert!(sessions
            .remember_app_server("https://app-server.example.com", 1_700_000_000)
            .is_err());
        assert!(sessions.store.keys().is_empty());
    }

    #[test]
    fn forgetting_the_connector_token_leaves_the_session() {
        let (sessions, _dir) = sessions_with(
            MemStore::new("piekstra.tplc")
                .with(SESSION_KEY, &blob("k"))
                .with(pk_cli_mcp::HTTP_TOKEN_ACCOUNT, "dummy-connector-token"),
        );
        assert!(sessions.forget_connector_token().unwrap());
        assert_eq!(sessions.store.keys(), [SESSION_KEY]);
        assert!(!sessions.forget_connector_token().unwrap());
    }

    /// The first write fails before anything is spent. A refresh token TP-Link retired while the
    /// keychain refused the new one would end the session.
    #[test]
    fn a_keychain_that_refuses_writes_spends_no_refresh_token() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut stored = tokens("k");
        stored.refresh_token = Some("dummy-refresh".into());
        stored.regional_url = format!("http://{}", listener.local_addr().unwrap());
        let store = MemStore::new("piekstra.tplc")
            .with(SESSION_KEY, &serde_json::to_string(&stored).unwrap());
        store.fail_writes.set(true);
        let (sessions, _dir) = sessions_with(store);

        let mut held = stored.clone();
        let err = block_on(refresh(&sessions, &mut held, CloudType::Kasa, false)).unwrap_err();
        assert!(err.to_string().contains("simulated write failure"), "{err}");
        assert!(listener.accept().is_err(), "the grant was sent");
    }

    /// The session was renewed while this process waited: its token is the answer, and there is
    /// no refresh token here for a grant to spend, so a grant would fail.
    #[test]
    fn a_session_another_process_renewed_is_taken_as_it_is() {
        let (sessions, _dir) =
            sessions_with(MemStore::new("piekstra.tplc").with(SESSION_KEY, &blob("new")));
        let mut held = tokens("old");
        block_on(refresh(&sessions, &mut held, CloudType::Kasa, false)).unwrap();
        assert_eq!(held.token, "new");
    }

    /// `logout` ran while this process held a token: it stays logged out.
    #[test]
    fn a_refresh_after_a_logout_does_not_store_the_session_again() {
        let (sessions, _dir) = sessions_with(MemStore::new("piekstra.tplc"));
        let mut held = tokens("k");
        let err = block_on(refresh(&sessions, &mut held, CloudType::Kasa, false)).unwrap_err();
        assert_eq!(err.exit_code(), 3);
        assert!(sessions.store.keys().is_empty());
    }

    #[test]
    fn with_refresh_passes_success_and_other_errors_through_untouched() {
        let (sessions, _dir) = sessions_with(MemStore::new("piekstra.tplc"));
        let mut t = tokens("k");
        let calls = Cell::new(0);
        let ok = block_on(with_refresh(
            &sessions,
            &mut t,
            CloudType::Kasa,
            false,
            |_| {
                calls.set(calls.get() + 1);
                async { Ok::<_, AppError>("data") }
            },
        ))
        .unwrap();
        assert_eq!(ok, "data");
        assert_eq!(calls.get(), 1);

        calls.set(0);
        let err = block_on(with_refresh(
            &sessions,
            &mut t,
            CloudType::Kasa,
            false,
            |_| {
                calls.set(calls.get() + 1);
                async {
                    Err::<(), _>(AppError::Api {
                        message: "boom".into(),
                        error_code: Some(-1),
                    })
                }
            },
        ))
        .unwrap_err();
        assert_eq!(err.exit_code(), 5);
        assert_eq!(calls.get(), 1, "a non-auth error is never retried");
    }

    #[test]
    fn with_refresh_reports_the_refresh_failure_and_does_not_retry() {
        // No refresh token: refresh fails before any request.
        let (sessions, _dir) =
            sessions_with(MemStore::new("piekstra.tplc").with(SESSION_KEY, &blob("k")));
        let mut t = tokens("k");
        let calls = Cell::new(0);
        let err = block_on(with_refresh(
            &sessions,
            &mut t,
            CloudType::Kasa,
            false,
            |_| {
                calls.set(calls.get() + 1);
                async {
                    Err::<(), _>(AppError::TokenExpired {
                        message: "expired".into(),
                        error_code: Some(-20651),
                    })
                }
            },
        ))
        .unwrap_err();
        assert_eq!(err.exit_code(), 3);
        assert!(err.to_string().contains("auth login"), "{err}");
        assert_eq!(calls.get(), 1, "no retry once the refresh failed");
    }
}
