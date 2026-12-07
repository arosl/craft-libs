//! Unix systems with no native form here (NetBSD, OpenBSD and others): each step is unsupported.

use std::io;

use io_lifetimes::AsFilelike;

use super::{FileSystem, Identity, PublishError};

fn unsupported() -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, "native storage steps are not available on this system")
}

pub(super) fn publish_no_replace(_: &impl AsFilelike, _: &str, _: &impl AsFilelike, _: &str) -> Result<(), PublishError> {
    Err(PublishError::Unsupported)
}

pub(super) fn sync(_: &impl AsFilelike) -> io::Result<()> {
    Err(unsupported())
}

pub(super) fn sync_dir(_: &impl AsFilelike) -> io::Result<()> {
    Err(unsupported())
}

pub(super) fn identity(_: &impl AsFilelike) -> io::Result<Identity> {
    Err(unsupported())
}

pub(super) fn file_system(_: &impl AsFilelike) -> io::Result<FileSystem> {
    Err(unsupported())
}

pub(super) fn allocate(_: &impl AsFilelike, _: u64) -> io::Result<()> {
    Err(unsupported())
}
