//! Integration tests of craft-atomic: the native steps on the file system of the temporary
//! folder. Files of a few bytes; the reserve case allocates 4 MiB.

#![cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_vendor = "apple", windows))]

use craft_atomic::native::{PublishError, allocate, file_system, identity, publish_no_replace, sync, sync_dir, try_lock_exclusive};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// The variable that makes the test binary a helper process (see [`helper_process`]).
const HELPER: &str = "CRAFT_ATOMIC_NATIVE_HELPER";

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!("craft-atomic-native-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A folder handle. On Windows it shares delete access, so the folder itself can be published.
fn dir(path: &Path) -> File {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_BACKUP_SEMANTICS).open(path).unwrap()
    }
    #[cfg(not(windows))]
    File::open(path).unwrap()
}

#[test]
fn publication_never_replaces_a_file_or_a_folder() {
    let tmp = TempDir::new("publish");
    let root = tmp.0.as_path();
    let d = dir(root);
    assert!(file_system(&d).unwrap().is_local(), "the temporary folder must be on a local file system");
    std::fs::write(root.join("a"), b"new").unwrap();
    std::fs::write(root.join("b"), b"old").unwrap();
    let moved = identity(File::open(root.join("a")).unwrap()).unwrap();

    // An existing file is kept, and so is the source.
    assert!(matches!(publish_no_replace(&d, "a", &d, "b"), Err(PublishError::Exists)));
    assert_eq!(std::fs::read(root.join("b")).unwrap(), b"old");
    assert_eq!(std::fs::read(root.join("a")).unwrap(), b"new");
    // A new name is taken; the object keeps its identity across the move.
    publish_no_replace(&d, "a", &d, "c").unwrap();
    assert!(!root.join("a").exists());
    let c = File::open(root.join("c")).unwrap();
    assert_eq!(identity(&c).unwrap(), moved);
    // A read-only file handle and a folder handle are flushed.
    sync(&c).unwrap();
    sync_dir(&d).unwrap();

    // Folders: an empty folder and a full one under the final name are kept.
    for f in ["d1", "empty", "full", "tmp", "final"] {
        std::fs::create_dir(root.join(f)).unwrap();
    }
    std::fs::write(root.join("d1/inside"), b"1").unwrap();
    std::fs::write(root.join("full/other"), b"2").unwrap();
    for existing in ["empty", "full", "c"] {
        assert!(matches!(publish_no_replace(&d, "d1", &d, existing), Err(PublishError::Exists)), "{existing} was replaced");
    }
    assert_eq!(std::fs::read_dir(root.join("empty")).unwrap().count(), 0);
    assert_eq!(std::fs::read(root.join("full/other")).unwrap(), b"2");
    publish_no_replace(&d, "d1", &d, "d2").unwrap();
    assert_eq!(std::fs::read(root.join("d2/inside")).unwrap(), b"1");

    // From one folder to another of the same file system, as from a staging folder.
    std::fs::write(root.join("tmp/t"), b"t").unwrap();
    publish_no_replace(dir(&root.join("tmp")), "t", dir(&root.join("final")), "t").unwrap();
    assert_eq!(std::fs::read(root.join("final/t")).unwrap(), b"t");
}

/// Runs the helper process (this test binary) with `task` and the lock file `path`, and gives
/// its exit code.
fn helper(task: &str, path: &Path) -> i32 {
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["integration::native::helper_process", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(HELPER, format!("{task}:{}", path.display()))
        .status()
        .unwrap();
    status.code().unwrap_or(-1)
}

/// Not a test: the body of a helper process. `lock:<path>` exits 0 when it took the lock of
/// `<path>` (it ends with the lock held, as a crashed holder does), 3 when another holds it.
#[test]
#[ignore = "a helper process of the lock test"]
fn helper_process() {
    let Ok(task) = std::env::var(HELPER) else { return };
    let Some(path) = task.strip_prefix("lock:") else { std::process::exit(2) };
    let file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let code = match try_lock_exclusive(&file) {
        Ok(true) => 0,
        Ok(false) => 3,
        Err(_) => 4,
    };
    std::process::exit(code);
}

#[test]
fn the_lock_excludes_another_path_and_another_process() {
    let tmp = TempDir::new("lock");
    let store = tmp.0.join("p");
    std::fs::create_dir_all(store.join("sub")).unwrap();
    let lock = store.join("lock");
    std::fs::write(&lock, b"").unwrap();
    let open = |path: &Path| std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let holder = open(&lock);
    assert!(try_lock_exclusive(&holder).unwrap());

    // The same file by another path is the same lock.
    let mut paths = vec![store.join("sub").join("..").join("lock")];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&store, tmp.0.join("link")).unwrap();
        paths.push(tmp.0.join("link/lock"));
    }
    #[cfg(windows)]
    paths.push(tmp.0.join("P").join("LOCK"));
    for path in &paths {
        assert!(!try_lock_exclusive(open(path)).unwrap(), "{} took the lock", path.display());
    }
    // Another process does not get it.
    assert_eq!(helper("lock", &paths[0]), 3);
    // Once the holder closes, another process takes it and ends without an unlock: a lock that
    // an ended process left is not a live lock.
    drop(holder);
    assert_eq!(helper("lock", &lock), 0);
    assert!(try_lock_exclusive(open(&lock)).unwrap());
}

#[test]
fn the_reserve_is_allocated_storage_not_a_sparse_length() {
    const LEN: u64 = 4 << 20;
    let tmp = TempDir::new("reserve");
    let path = tmp.0.join("reserve");
    let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).unwrap();
    for _ in 0..2 {
        allocate(&file, LEN).unwrap();
        sync(&file).unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        assert!(meta.len() >= LEN);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert!(meta.blocks() * 512 >= LEN, "{} bytes allocated", meta.blocks() * 512);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x200;
            assert_eq!(meta.file_attributes() & FILE_ATTRIBUTE_SPARSE_FILE, 0);
        }
        // Released, then allocated again: the second pass is the restore after a recovery.
        file.set_len(0).unwrap();
        sync(&file).unwrap();
    }
}
