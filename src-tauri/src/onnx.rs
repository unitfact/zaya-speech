use std::path::Path;

use anyhow::{anyhow, Result};
use ort::{environment::Environment, session::Session};

pub fn session_from_file(env: &Environment, path: &Path, threads: usize) -> Result<Session> {
    Session::builder(env)?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow!("{}: {e}", path.display()))
}

pub fn session_from_memory(env: &Environment, bytes: &[u8], threads: usize) -> Result<Session> {
    Session::builder(env)?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_memory(bytes)
        .map_err(|e| anyhow!("{e}"))
}
