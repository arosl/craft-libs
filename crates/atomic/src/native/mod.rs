//! Native storage steps on open folder handles, for apps that keep their own crash-safe store
//! (a content store, a project folder with a single writer) and need the steps one at a time
//! rather than a whole save.
//!
//! - [`publish_no_replace`]: give a file or a folder its final name in one step that fails when
//!   the name exists. A check for absence followed by a rename is not this operation.
//! - [`sync`], [`sync_dir`]: flush a file's data or a folder's entries. Unlike the folder flush
//!   of [`atomic_write`](crate::atomic_write), a failed flush is always an error: the caller must
//!   not report the write as durable.
//! - [`try_lock_exclusive`]: the operating-system lock of a single-instance lock file.
//! - [`identity`]: the volume and file id of an open object, stable across a move;
//!   [`stored_identity`] adds the creation time, for an identity that is kept (a file system
//!   can give a file id again after a deletion).
//! - [`file_system`]: the kind of file system of an open folder, from what the operating system
//!   reports, not from the form of the path.
//! - [`allocate`]: allocate real storage for a file (a recovery reserve), not a sparse length.
//!
//! Names are single path components relative to an open folder handle, so an operation cannot
//! leave the folder through `..`, an absolute path, or a link in a middle component.
//!
//! Handles are anything that `io-lifetimes` calls file-like: a `std` or `cap-std` file or folder
//! (a file descriptor on Unix, a handle on Windows). Each system call comes from `std`, `rustix`
//! (Linux, Android, FreeBSD, Apple), or `winx` and `winsafe` (Windows). Other Unix systems get
//! [`io::ErrorKind::Unsupported`] from each step; WebAssembly has no file handles and no module.
//!
//! [`observe`]: tests see each native step before it runs, and can fail it.

use std::fmt;
use std::io;
use std::time::{SystemTime, UNIX_EPOCH};

pub use io_lifetimes::AsFilelike;

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_vendor = "apple"))]
mod unix;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_vendor = "apple"))]
use unix as sys;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as sys;

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_vendor = "apple", windows)))]
mod other;
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_vendor = "apple", windows)))]
use other as sys;

/// The result of a publication that did not happen.
#[derive(Debug)]
#[non_exhaustive]
pub enum PublishError {
    /// The final name exists. Nothing was replaced, and the source is still in its place.
    Exists,
    /// The file system cannot publish with no replacement. Nothing was published.
    Unsupported,
    /// Another error of the operating system. Nothing was published.
    Io(io::Error),
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PublishError::Exists => f.write_str("the final name exists"),
            PublishError::Unsupported => f.write_str("the file system cannot publish with no replacement"),
            PublishError::Io(e) => write!(f, "publication failed: {e}"),
        }
    }
}

impl std::error::Error for PublishError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PublishError::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// The identity of an open file or folder: the volume and the file id. A move in the same
/// volume keeps it; a copy does not. A file system can give a file id again after a deletion,
/// so this identifies a live object only; [`StoredIdentity`] is the one to keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Identity {
    /// The device (Unix) or the volume serial number (Windows).
    pub volume: u64,
    /// The inode (Unix) or the file index (Windows).
    pub file: u64,
}

/// The identity of a folder or file as it is kept across sessions: the volume, the file id, and
/// the creation time that the file system reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StoredIdentity {
    /// The volume and file id.
    pub identity: Identity,
    /// Nanoseconds from the Unix epoch; `None` where the file system reports no creation time.
    pub created_ns: Option<i128>,
}

impl StoredIdentity {
    /// Whether `live` is the object that this identity was taken from. With no creation time
    /// on either side the answer is `false`: a reused file id is not taken for the same object.
    pub fn confirms(&self, live: &StoredIdentity) -> bool {
        self.identity == live.identity && self.created_ns.is_some() && self.created_ns == live.created_ns
    }
}

/// The kind of file system of an open folder.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FileSystem {
    /// A local file system on which the lock, publication with no replacement, and the
    /// flushes are known to work.
    Local(&'static str),
    /// A network or cluster file system: the lock proves nothing there.
    Network(&'static str),
    /// A file system that this build does not know to be local (its name or number).
    Unknown(String),
}

impl FileSystem {
    /// Whether a single writer may rely on the lock and the flushes here.
    pub fn is_local(&self) -> bool {
        matches!(self, FileSystem::Local(_))
    }
}

/// Checks that `name` is one path component.
fn component(name: &str) -> io::Result<&str> {
    let bad = name.is_empty()
        || name.len() > 255
        || name == "."
        || name == ".."
        || name.bytes().any(|b| b == b'/' || b == 0 || b == b'\\' || (cfg!(windows) && b == b':'));
    if bad {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("not one path component: {name:?}")));
    }
    Ok(name)
}

/// Gives the file or folder `from` in `from_dir` the final name `to` in `to_dir`, in one step
/// that fails with [`PublishError::Exists`] when `to` exists. Both folders must be on one file
/// system. The caller flushes the content before and the folder of `to` after. On Windows no
/// handle may be open on a folder that is published without delete sharing (`cap-std` opens
/// folders that way).
pub fn publish_no_replace(from_dir: impl AsFilelike, from: &str, to_dir: impl AsFilelike, to: &str) -> Result<(), PublishError> {
    let from = component(from).map_err(PublishError::Io)?;
    let to = component(to).map_err(PublishError::Io)?;
    observe::step(|| observe::Step::Publish { from: from.to_string(), to: to.to_string() }).map_err(PublishError::Io)?;
    sys::publish_no_replace(&from_dir, from, &to_dir, to)
}

/// Flushes a file's data and size to stable storage (`F_FULLFSYNC` on Apple systems, with a
/// plain `fsync` where the file system refuses it). `file` can be open for reading only.
pub fn sync(file: impl AsFilelike) -> io::Result<()> {
    observe::step(|| observe::Step::Sync(sys::identity(&file).ok()))?;
    sys::sync(&file)
}

/// Flushes a folder's entries to stable storage. `dir` can be a path-only handle (as `cap-std`
/// opens folders): the folder is opened again to flush it. Every failure is returned, also on a
/// file system that cannot flush folders.
pub fn sync_dir(dir: impl AsFilelike) -> io::Result<()> {
    observe::step(|| observe::Step::SyncDir(sys::identity(&dir).ok()))?;
    sys::sync_dir(&dir)
}

/// Takes the exclusive operating-system lock of an open lock file with no wait. `Ok(false)`:
/// another open file (in this process or another) holds it. The lock ends when the file is
/// closed or the process ends, so a lock file that a crashed process left is not a live lock.
pub fn try_lock_exclusive(file: impl AsFilelike) -> io::Result<bool> {
    observe::step(|| observe::Step::Lock)?;
    match file.as_filelike_view::<std::fs::File>().try_lock() {
        Ok(()) => Ok(true),
        Err(std::fs::TryLockError::WouldBlock) => Ok(false),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// The identity of an open file or folder.
pub fn identity(object: impl AsFilelike) -> io::Result<Identity> {
    sys::identity(&object)
}

/// The identity of an open folder or file as it is kept, with its creation time.
pub fn stored_identity(object: impl AsFilelike) -> io::Result<StoredIdentity> {
    let identity = sys::identity(&object)?;
    let created = object.as_filelike_view::<std::fs::File>().metadata()?.created().ok();
    let created_ns = created.map(|t| match t.duration_since(UNIX_EPOCH) {
        Ok(d) => i128::try_from(d.as_nanos()).unwrap_or(i128::MAX),
        Err(e) => -i128::try_from(e.duration().as_nanos()).unwrap_or(i128::MAX),
    });
    Ok(StoredIdentity { identity, created_ns })
}

/// The kind of file system of an open file or folder.
pub fn file_system(object: impl AsFilelike) -> io::Result<FileSystem> {
    sys::file_system(&object)
}

/// Allocates `len` bytes of real storage for an open file from offset 0, not a sparse length:
/// `fallocate` on Linux, else bytes written that no compression or deduplication can store in
/// less space. The file length becomes at least `len`; the caller flushes it.
pub fn allocate(file: impl AsFilelike, len: u64) -> io::Result<()> {
    observe::step(|| observe::Step::Allocate)?;
    sys::allocate(&file, len)
}

/// Writes bytes that do not compress from the end of `file` up to `len` (the portable form of
/// [`allocate`]).
#[cfg_attr(not(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_vendor = "apple", windows)), allow(dead_code))]
fn fill(file: &std::fs::File, len: u64) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut at = file.metadata()?.len();
    if at >= len {
        return Ok(());
    }
    // xorshift64*, seeded per call: different files hold different bytes (no deduplication).
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    #[allow(clippy::cast_possible_truncation)]
    let mut state = ((nanos as u64) ^ (u64::from(std::process::id()) << 32)) | 1;
    let mut writer = file;
    writer.seek(SeekFrom::Start(at))?;
    let mut block = vec![0u8; 1 << 20];
    while at < len {
        for word in block.as_chunks_mut::<8>().0 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            *word = state.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        }
        let n = usize::try_from((len - at).min(block.len() as u64)).unwrap_or(block.len());
        writer.write_all(block.get(..n).unwrap_or_default())?;
        at += n as u64;
    }
    Ok(())
}

/// The kind of a Linux file system by its `statfs` magic number (linux/magic.h).
pub fn classify_linux(magic: u32) -> FileSystem {
    match magic {
        0xEF53 => FileSystem::Local("ext4"),
        0x5846_5342 => FileSystem::Local("xfs"),
        0x9123_683E => FileSystem::Local("btrfs"),
        0x0102_1994 => FileSystem::Local("tmpfs"),
        0xF2F5_2010 => FileSystem::Local("f2fs"),
        0x2FC1_2FC1 => FileSystem::Local("zfs"),
        0xCA45_1A4E => FileSystem::Local("bcachefs"),
        0x3153_464A => FileSystem::Local("jfs"),
        0x794C_7630 => FileSystem::Local("overlayfs"),
        0x6969 => FileSystem::Network("nfs"),
        0x517B => FileSystem::Network("smb"),
        0xFF53_4D42 => FileSystem::Network("cifs"),
        0xFE53_4D42 => FileSystem::Network("smb2"),
        0x7375_7245 => FileSystem::Network("coda"),
        0x5346_414F | 0x6B41_4653 => FileSystem::Network("afs"),
        0x00C3_6400 => FileSystem::Network("ceph"),
        0x0102_1997 => FileSystem::Network("9p"),
        0x0116_1970 => FileSystem::Network("gfs2"),
        0x7461_636F => FileSystem::Network("ocfs2"),
        0x0BD0_0BD0 => FileSystem::Network("lustre"),
        // FUSE can be a network file system (sshfs, rclone): not known to be local.
        other => FileSystem::Unknown(format!("{other:#x}")),
    }
}

/// The kind of a macOS or FreeBSD file system by its `statfs` type name and its `MNT_LOCAL`
/// flag. Local needs both: a known local type and the flag.
pub fn classify_bsd(type_name: &str, mnt_local: bool) -> FileSystem {
    const LOCAL: [&str; 5] = ["apfs", "hfs", "ufs", "zfs", "tmpfs"];
    const NETWORK: [&str; 7] = ["nfs", "smbfs", "afpfs", "webdav", "cifs", "ftp", "p9fs"];
    if let Some(name) = NETWORK.iter().find(|n| **n == type_name) {
        return FileSystem::Network(name);
    }
    match LOCAL.iter().find(|n| **n == type_name) {
        Some(name) if mnt_local => FileSystem::Local(name),
        // Includes read-only media such as cd9660: never a writable store.
        _ => FileSystem::Unknown(format!("{type_name}{}", if mnt_local { "" } else { " (not local)" })),
    }
}

/// The kind of a Windows file system by the drive type of its volume (`GetDriveType`) and the
/// file-system name (`GetVolumeInformation`).
pub fn classify_windows(drive_type: u32, type_name: &str) -> FileSystem {
    const DRIVE_REMOVABLE: u32 = 2;
    const DRIVE_FIXED: u32 = 3;
    const DRIVE_REMOTE: u32 = 4;
    const DRIVE_RAMDISK: u32 = 6;
    if drive_type == DRIVE_REMOTE {
        return FileSystem::Network("windows network drive");
    }
    let known = matches!(drive_type, DRIVE_REMOVABLE | DRIVE_FIXED | DRIVE_RAMDISK);
    match type_name {
        "NTFS" if known => FileSystem::Local("NTFS"),
        "ReFS" if known => FileSystem::Local("ReFS"),
        other => FileSystem::Unknown(format!("{other} (drive type {drive_type})")),
    }
}

/// Test access to the native steps of the calling thread.
///
/// An observer that a test sets sees each step before it runs, on the thread that runs it, and
/// can fail it with an error (an injected fault) or end the process there (an injected stop).
/// Steps that the observer itself runs are not observed. With no observer a step costs one
/// thread-local read.
pub mod observe {
    use std::cell::RefCell;
    use std::io;

    use super::Identity;

    /// One native step.
    #[derive(Clone, Debug, PartialEq, Eq)]
    #[non_exhaustive]
    pub enum Step {
        /// A publication of `from` under `to`.
        Publish {
            /// The name the object has.
            from: String,
            /// The final name.
            to: String,
        },
        /// A flush of a file's data (its identity, where it could be read).
        Sync(Option<Identity>),
        /// A flush of a folder's entries (its identity, where it could be read).
        SyncDir(Option<Identity>),
        /// An attempt to take a lock.
        Lock,
        /// An allocation of storage.
        Allocate,
    }

    /// The observer of a thread.
    pub type Observer = Box<dyn FnMut(&Step) -> io::Result<()>>;

    thread_local! {
        static OBSERVER: RefCell<Option<Observer>> = const { RefCell::new(None) };
    }

    /// Sets the observer of this thread (`None` removes it) and gives the one before.
    pub fn set(observer: Option<Observer>) -> Option<Observer> {
        OBSERVER.with(|o| o.replace(observer))
    }

    pub(super) fn step(make: impl FnOnce() -> Step) -> io::Result<()> {
        let Some(mut observer) = OBSERVER.with(|o| o.borrow_mut().take()) else { return Ok(()) };
        let result = observer(&make());
        OBSERVER.with(|o| {
            let mut slot = o.borrow_mut();
            // The observer may have set a new one while it ran: that one wins.
            if slot.is_none() {
                *slot = Some(observer);
            }
        });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_system_kinds_are_decided_from_the_report_and_not_sure_is_not_local() {
        assert_eq!(classify_linux(0xEF53), FileSystem::Local("ext4"));
        assert_eq!(classify_linux(0x6969), FileSystem::Network("nfs"));
        // FUSE (sshfs, rclone) can be remote.
        assert!(matches!(classify_linux(0x6573_5546), FileSystem::Unknown(_)));
        assert_eq!(classify_bsd("apfs", true), FileSystem::Local("apfs"));
        assert_eq!(classify_bsd("smbfs", false), FileSystem::Network("smbfs"));
        // A local type name without MNT_LOCAL, and an unknown type, are not local.
        assert!(matches!(classify_bsd("apfs", false), FileSystem::Unknown(_)));
        assert!(matches!(classify_bsd("macfuse", true), FileSystem::Unknown(_)));
        assert!(matches!(classify_bsd("cd9660", true), FileSystem::Unknown(_)));
        assert_eq!(classify_windows(3, "NTFS"), FileSystem::Local("NTFS"));
        // A mapped drive reports NTFS of the server: the drive type decides.
        assert!(matches!(classify_windows(4, "NTFS"), FileSystem::Network(_)));
        assert!(matches!(classify_windows(3, "FAT32"), FileSystem::Unknown(_)));
    }

    #[test]
    fn a_stored_identity_without_a_creation_time_confirms_nothing() {
        let identity = Identity { volume: 1, file: 2 };
        let with = StoredIdentity { identity, created_ns: Some(5) };
        let without = StoredIdentity { identity, created_ns: None };
        assert!(with.confirms(&with));
        assert!(!without.confirms(&without));
        assert!(!with.confirms(&StoredIdentity { identity, created_ns: Some(6) }));
    }

    #[test]
    fn a_name_that_is_not_one_component_is_refused_before_any_call() {
        for bad in ["", ".", "..", "a/b", "../x", "a\\b", "a\0b"] {
            assert!(component(bad).is_err(), "{bad:?}");
        }
        assert!(component("final.tmp").is_ok());
    }
}
