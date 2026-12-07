//! Linux, Android, FreeBSD and Apple systems: `rustix` system calls on the descriptors.

use std::fs::File;
use std::io;

use io_lifetimes::AsFilelike;
use rustix::io::Errno;

use super::{FileSystem, Identity, PublishError};

/// Linux: `renameat2(RENAME_NOREPLACE)`. macOS: `renameatx_np(RENAME_EXCL)`. Both for files
/// and folders, one call that fails with `EEXIST`.
#[cfg(any(target_os = "linux", target_vendor = "apple"))]
pub(super) fn publish_no_replace(from_dir: &impl AsFilelike, from: &str, to_dir: &impl AsFilelike, to: &str) -> Result<(), PublishError> {
    use rustix::fs::RenameFlags;
    match rustix::fs::renameat_with(from_dir.as_fd(), from, to_dir.as_fd(), to, RenameFlags::NOREPLACE) {
        Ok(()) => Ok(()),
        Err(Errno::EXIST) => Err(PublishError::Exists),
        Err(e) if unsupported(e) => Err(PublishError::Unsupported),
        Err(e) => Err(PublishError::Io(e.into())),
    }
}

/// FreeBSD and Android (no rename flag that `rustix` gives there): a file gets its
/// final name by `linkat`, which fails with `EEXIST`, and then loses its temporary name. A
/// folder (which has no hard links) first reserves its final name with `mkdirat`, which fails
/// with `EEXIST`; `renameat` then replaces only that empty folder of its own, and fails if
/// anything was put into it. A stop between the two steps leaves an empty folder under the
/// final name, never a partial one.
#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
pub(super) fn publish_no_replace(from_dir: &impl AsFilelike, from: &str, to_dir: &impl AsFilelike, to: &str) -> Result<(), PublishError> {
    publish_by_link_or_reservation(from_dir, from, to_dir, to)
}

/// The FreeBSD form; built on every Unix system, so that its cases also run where the build is
/// tested most.
#[cfg_attr(any(target_os = "linux", target_vendor = "apple"), allow(dead_code))]
fn publish_by_link_or_reservation(from_dir: &impl AsFilelike, from: &str, to_dir: &impl AsFilelike, to: &str) -> Result<(), PublishError> {
    use rustix::fs::{AtFlags, FileType, Mode};
    let (from_fd, to_fd) = (from_dir.as_fd(), to_dir.as_fd());
    let stat = rustix::fs::statat(from_fd, from, AtFlags::SYMLINK_NOFOLLOW).map_err(io_error)?;
    if FileType::from_raw_mode(stat.st_mode) == FileType::Directory {
        match rustix::fs::mkdirat(to_fd, to, Mode::from_raw_mode(0o700)) {
            Ok(()) => {}
            Err(Errno::EXIST) => return Err(PublishError::Exists),
            Err(e) if unsupported(e) => return Err(PublishError::Unsupported),
            Err(e) => return Err(PublishError::Io(e.into())),
        }
        return match rustix::fs::renameat(from_fd, from, to_fd, to) {
            Ok(()) => Ok(()),
            Err(e) => {
                // Only an empty folder is removed: one that another process filled stays.
                let _ = rustix::fs::unlinkat(to_fd, to, AtFlags::REMOVEDIR);
                match e {
                    Errno::NOTEMPTY | Errno::EXIST => Err(PublishError::Exists),
                    e => Err(PublishError::Io(e.into())),
                }
            }
        };
    }
    match rustix::fs::linkat(from_fd, from, to_fd, to, AtFlags::empty()) {
        Ok(()) => {
            // The publication is done; a temporary name that stays is left to the clean-up.
            let _ = rustix::fs::unlinkat(from_fd, from, AtFlags::empty());
            Ok(())
        }
        Err(Errno::EXIST) => Err(PublishError::Exists),
        Err(Errno::PERM | Errno::MLINK) => Err(PublishError::Unsupported),
        Err(e) if unsupported(e) => Err(PublishError::Unsupported),
        Err(e) => Err(PublishError::Io(e.into())),
    }
}

fn unsupported(e: Errno) -> bool {
    #[cfg(target_vendor = "apple")]
    if e == Errno::NOTSUP {
        return true;
    }
    matches!(e, Errno::INVAL | Errno::NOSYS | Errno::OPNOTSUPP)
}

#[cfg_attr(any(target_os = "linux", target_vendor = "apple"), allow(dead_code))]
fn io_error(e: Errno) -> PublishError {
    PublishError::Io(e.into())
}

/// `fsync`; on Apple systems `F_FULLFSYNC` (an `fsync` there leaves the data in the drive
/// cache), with `fsync` only where the file system refuses it ([`crate::sync_file`]).
pub(super) fn sync(file: &impl AsFilelike) -> io::Result<()> {
    crate::sync_file(&file.as_filelike_view::<File>())
}

/// The folder opened again for reading (a path-only handle cannot be flushed), then flushed.
pub(super) fn sync_dir(dir: &impl AsFilelike) -> io::Result<()> {
    use rustix::fs::{Mode, OFlags};
    let readable = rustix::fs::openat(dir.as_fd(), ".", OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC, Mode::empty())?;
    crate::sync_file(&File::from(readable))
}

pub(super) fn identity(object: &impl AsFilelike) -> io::Result<Identity> {
    let st = rustix::fs::fstat(object.as_fd())?;
    // dev_t is signed on macOS; the bits are the identity.
    #[allow(clippy::cast_sign_loss, clippy::unnecessary_cast, clippy::useless_conversion)]
    Ok(Identity { volume: st.st_dev as u64, file: st.st_ino as u64 })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn file_system(object: &impl AsFilelike) -> io::Result<FileSystem> {
    let st = rustix::fs::fstatfs(object.as_fd())?;
    // The magic numbers of linux/magic.h; the cast keeps the 32 bits of the magic.
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    Ok(super::classify_linux(st.f_type as u32))
}

/// macOS and the BSDs: the type name and the `MNT_LOCAL` flag of `fstatfs`.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(super) fn file_system(object: &impl AsFilelike) -> io::Result<FileSystem> {
    const MNT_LOCAL: u64 = 0x0000_1000;
    let st = rustix::fs::fstatfs(object.as_fd())?;
    #[allow(clippy::cast_sign_loss)]
    let name: String = st.f_fstypename.iter().take_while(|c| **c != 0).map(|c| char::from(*c as u8)).collect();
    #[allow(clippy::unnecessary_cast, clippy::cast_sign_loss)]
    let local = (st.f_flags as u64) & MNT_LOCAL != 0;
    Ok(super::classify_bsd(&name, local))
}

/// Linux: `fallocate` (no sparse range), or the portable fill where the file system has none.
#[cfg(target_os = "linux")]
pub(super) fn allocate(file: &impl AsFilelike, len: u64) -> io::Result<()> {
    use rustix::fs::FallocateFlags;
    match rustix::fs::fallocate(file.as_fd(), FallocateFlags::empty(), 0, len) {
        Ok(()) => Ok(()),
        Err(Errno::OPNOTSUPP | Errno::NOSYS) => super::fill(&file.as_filelike_view::<std::fs::File>(), len),
        Err(e) => Err(e.into()),
    }
}

/// macOS and the BSDs: written bytes that no compression stores in less space. `posix_fallocate`
/// is refused by ZFS, and on a copy-on-write file system an allocation alone does not hold the
/// space.
#[cfg(not(target_os = "linux"))]
pub(super) fn allocate(file: &impl AsFilelike, len: u64) -> io::Result<()> {
    super::fill(&file.as_filelike_view::<std::fs::File>(), len)
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use super::publish_by_link_or_reservation as publish;
    use crate::native::PublishError;

    #[test]
    fn the_link_or_reservation_form_never_replaces_a_file_or_a_folder() {
        let root = std::env::temp_dir().join(format!("craft-atomic-native-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir(&root).unwrap();
        let d = File::open(&root).unwrap();
        std::fs::write(root.join("a"), b"new").unwrap();
        std::fs::write(root.join("b"), b"old").unwrap();
        assert!(matches!(publish(&d, "a", &d, "b"), Err(PublishError::Exists)));
        assert_eq!(std::fs::read(root.join("b")).unwrap(), b"old");
        publish(&d, "a", &d, "c").unwrap();
        assert!(!root.join("a").exists());
        assert_eq!(std::fs::read(root.join("c")).unwrap(), b"new");
        for f in ["d1", "empty", "full"] {
            std::fs::create_dir(root.join(f)).unwrap();
        }
        std::fs::write(root.join("d1/inside"), b"1").unwrap();
        std::fs::write(root.join("full/other"), b"2").unwrap();
        for existing in ["empty", "full", "c"] {
            assert!(matches!(publish(&d, "d1", &d, existing), Err(PublishError::Exists)), "{existing}");
        }
        assert_eq!(std::fs::read_dir(root.join("empty")).unwrap().count(), 0);
        publish(&d, "d1", &d, "d2").unwrap();
        assert_eq!(std::fs::read(root.join("d2/inside")).unwrap(), b"1");
        assert!(!root.join("d1").exists());
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
