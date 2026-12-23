//! Pure-`std` cross-process atomic file locking with stale-PID lease recovery
//! (`#![forbid(unsafe_code)]`, zero external crates).
//!
//! Serializes concurrent snapshot writes, WAL appends, binary `.awbin` updates, and
//! multi-agent hook invocations via atomic `O_CREAT | O_EXCL` (`OpenOptions::create_new(true)`)
//! lockfiles stamped with `(pid, acquired_ms, owner_token)`.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::{Result, WikiError};

static LOCK_NONCE: AtomicU64 = AtomicU64::new(1);

/// Configuration governing lock acquisition retries and stale-lease recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileLockConfig {
    /// Maximum wait duration before failing with a contention timeout (default `5_000 ms`).
    pub timeout_ms: u64,
    /// Lock lease age after which an unrefreshed lockfile is considered stale (default `30_000 ms`).
    pub stale_after_ms: u64,
    /// Initial retry sleep interval in milliseconds (exponentially backed off up to `25 ms`).
    pub initial_backoff_ms: u64,
}

impl Default for FileLockConfig {
    fn default() -> Self {
        Self {
            timeout_ms: 5_000,
            stale_after_ms: 30_000,
            initial_backoff_ms: 1,
        }
    }
}

/// Telemetry captured when acquiring a [`FileLockGuard`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LockAcquireStats {
    /// Number of contention retries performed before acquiring the lock.
    pub retries: usize,
    /// Whether a stale/dead-PID lockfile was safely recovered before acquisition.
    pub recovered_stale: bool,
}

/// RAII guard holding an exclusive cross-process lockfile on disk.
///
/// Removing the lockfile in `Drop` verifies the stored owner token first so a recovered
/// stale lock can never unlink a newer owner's lockfile.
#[derive(Debug)]
pub struct FileLockGuard {
    lock_path: PathBuf,
    owner_token: String,
    stats: LockAcquireStats,
}

impl FileLockGuard {
    /// Derives the canonical companion `.lock` path for any store/snapshot path.
    #[must_use]
    pub fn lock_path_for(target: impl AsRef<Path>) -> PathBuf {
        let p = target.as_ref();
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("store");
        p.with_file_name(format!("{stem}.lock"))
    }

    /// Acquires an exclusive lockfile for `target` using atomic `create_new(true)` semantics.
    pub fn acquire(target: impl AsRef<Path>, cfg: FileLockConfig) -> Result<Self> {
        let lock_path = Self::lock_path_for(target);
        if let Some(parent) = lock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let pid = std::process::id();
        let nonce = LOCK_NONCE.fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        let timeout = Duration::from_millis(cfg.timeout_ms.max(1));
        let mut backoff_ms = cfg.initial_backoff_ms.max(1);
        let mut stats = LockAcquireStats::default();

        loop {
            let now_ms = unix_now_ms();
            let owner_token = format!("{pid}:{now_ms}:{nonce}");
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut file) => {
                    let payload = format!("pid={pid}\nts_ms={now_ms}\ntoken={owner_token}\n");
                    let _ = file.write_all(payload.as_bytes());
                    let _ = file.flush();
                    return Ok(Self {
                        lock_path,
                        owner_token,
                        stats,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    if try_reap_stale_lock(&lock_path, now_ms, cfg.stale_after_ms) {
                        stats.recovered_stale = true;
                        continue;
                    }
                    if start.elapsed() >= timeout {
                        return Err(WikiError::InvalidInput(format!(
                            "timed out after {} ms waiting for store lock '{}'",
                            cfg.timeout_ms,
                            lock_path.display()
                        )));
                    }
                    stats.retries += 1;
                    thread::sleep(Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(25);
                }
                Err(err) => return Err(WikiError::Io(err)),
            }
        }
    }

    /// Returns lock acquisition telemetry (retries and stale-lock recovery).
    #[must_use]
    pub const fn stats(&self) -> &LockAcquireStats {
        &self.stats
    }

    /// Returns the lockfile path on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.lock_path
    }
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        if let Ok(raw) = fs::read_to_string(&self.lock_path)
            && raw
                .lines()
                .any(|line| line.strip_prefix("token=") == Some(self.owner_token.as_str()))
        {
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

/// Runs `op` while holding an exclusive cross-process lock on `target`.
pub fn with_store_lock<T>(
    target: impl AsRef<Path>,
    cfg: FileLockConfig,
    op: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let _guard = FileLockGuard::acquire(target, cfg)?;
    op()
}

fn try_reap_stale_lock(lock_path: &Path, now_ms: u64, stale_after_ms: u64) -> bool {
    let Ok(raw) = fs::read_to_string(lock_path) else {
        return false;
    };
    let mut holder_pid: Option<u32> = None;
    let mut ts_ms: Option<u64> = None;
    for line in raw.lines() {
        if let Some(v) = line.strip_prefix("pid=") {
            holder_pid = v.trim().parse::<u32>().ok();
        } else if let Some(v) = line.strip_prefix("ts_ms=") {
            ts_ms = v.trim().parse::<u64>().ok();
        }
    }
    let expired_by_age = ts_ms.is_some_and(|t| now_ms.saturating_sub(t) >= stale_after_ms);
    let dead_pid =
        holder_pid.is_some_and(|pid| pid != std::process::id() && is_pid_known_dead(pid));
    if expired_by_age || dead_pid {
        return fs::remove_file(lock_path).is_ok();
    }
    false
}

/// Checks whether `pid` is provably dead on Linux via `/proc` (zero `unsafe`).
/// On non-`/proc` platforms returns `false`, falling back safely to `stale_after_ms` lease expiry.
fn is_pid_known_dead(pid: u32) -> bool {
    if pid == 0 {
        return true;
    }
    let proc_root = Path::new("/proc");
    if !proc_root.is_dir() {
        return false;
    }
    !proc_root.join(pid.to_string()).exists()
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn atomic_lock_serializes_parallel_writers_and_recovers_stale_pid_locks() {
        let dir = std::env::temp_dir().join(format!(
            "agent_wiki_lock_test_{}_{}",
            std::process::id(),
            unix_now_ms()
        ));
        let _ = fs::create_dir_all(&dir);
        let store_path = dir.join("store.json");
        let counter_path = dir.join("counter.txt");
        fs::write(&counter_path, "0").expect("init counter");

        // 1. Stale dead-PID lockfile must be automatically reaped and recovered!
        let lock_path = FileLockGuard::lock_path_for(&store_path);
        fs::write(&lock_path, "pid=99999999\nts_ms=1\ntoken=stale\n").expect("write stale");
        {
            let guard = FileLockGuard::acquire(
                &store_path,
                FileLockConfig {
                    timeout_ms: 1_000,
                    stale_after_ms: 10,
                    initial_backoff_ms: 1,
                },
            )
            .expect("should recover stale lock");
            assert!(guard.stats().recovered_stale);
        }
        assert!(!lock_path.exists(), "Drop must clean up lockfile");

        // 2. 8 concurrent threads doing read-modify-write under the lock must lose ZERO updates!
        let active_in_cs = Arc::new(AtomicUsize::new(0));
        let overlap_detected = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let sp = store_path.clone();
            let cp = counter_path.clone();
            let act = Arc::clone(&active_in_cs);
            let ov = Arc::clone(&overlap_detected);
            handles.push(thread::spawn(move || {
                for _ in 0..10 {
                    with_store_lock(&sp, FileLockConfig::default(), || {
                        let prev = act.fetch_add(1, Ordering::SeqCst);
                        if prev != 0 {
                            ov.fetch_add(1, Ordering::SeqCst);
                        }
                        let val: usize = fs::read_to_string(&cp)?.trim().parse().unwrap_or(0);
                        fs::write(&cp, (val + 1).to_string())?;
                        act.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    })
                    .expect("lock acquisition");
                }
            }));
        }
        for h in handles {
            h.join().expect("thread join");
        }
        let final_val: usize = fs::read_to_string(&counter_path)
            .expect("read counter")
            .trim()
            .parse()
            .expect("parse");
        assert_eq!(final_val, 80, "zero lost updates under 80 concurrent locks");
        assert_eq!(
            overlap_detected.load(Ordering::SeqCst),
            0,
            "strict mutual exclusion violated"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
