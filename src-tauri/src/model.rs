//! Locates the Parakeet model files, downloading them from Hugging Face on first run.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

const REPO: &str = "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main";
const FILES: [&str; 3] = ["vocab.txt", "decoder_joint-model.int8.onnx", "encoder-model.int8.onnx"];

fn complete(dir: &Path) -> bool {
    FILES.iter().all(|f| dir.join(f).is_file())
}

/// Reuses a Hugging Face cache (e.g. from onnx-asr or huggingface-cli) when it already has the files.
fn huggingface_cache() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let snapshots = Path::new(&home).join(".cache/huggingface/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/snapshots");
    fs::read_dir(snapshots).ok()?.flatten().map(|e| e.path()).find(|p| complete(p))
}

/// Returns a directory with all model files. `progress(done, total)` is called while downloading.
pub fn ensure(data_dir: &Path, mut progress: impl FnMut(u64, u64)) -> Result<PathBuf> {
    let dir = data_dir.join("parakeet-tdt-0.6b-v3-int8");
    if complete(&dir) {
        return Ok(dir);
    }
    if let Some(cached) = huggingface_cache() {
        return Ok(cached);
    }
    fs::create_dir_all(&dir)?;

    let mut sizes = Vec::new();
    for f in FILES {
        let resp = ureq::head(&format!("{REPO}/{f}")).call().with_context(|| format!("HEAD {f}"))?;
        let len = resp.headers().get("content-length").and_then(|v| v.to_str().ok()?.parse().ok()).unwrap_or(0);
        sizes.push(len);
    }
    let total: u64 = sizes.iter().sum();
    let mut done: u64 = FILES.iter().zip(&sizes).filter(|(f, _)| dir.join(f).is_file()).map(|(_, s)| *s).sum();

    for f in FILES {
        let target = dir.join(f);
        if target.is_file() {
            continue;
        }
        let part = dir.join(format!("{f}.part"));
        let resp = ureq::get(&format!("{REPO}/{f}")).call().with_context(|| format!("GET {f}"))?;
        let mut reader = resp.into_body().into_reader();
        let mut file = File::create(&part)?;
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            done += n as u64;
            progress(done, total);
        }
        file.sync_all()?;
        fs::rename(&part, &target)?;
    }
    Ok(dir)
}
