//! Background worker: model loading, audio capture, streaming recognition, caption text.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use serde::Serialize;

use crate::asr::{Parakeet, SAMPLE_RATE};
use crate::streaming::{StreamingTranscriber, Update};
use crate::transcript::Transcript;
use crate::vad::Vad;
use crate::{audio, model};

const MIN_STEP: f64 = 0.25; // seconds of new audio between recognition passes
const CLEAR_AFTER: Duration = Duration::from_secs(6);
const MAX_CHARS: usize = 600;

#[derive(Clone, Default, Serialize)]
pub struct Captions {
    #[serde(rename = "final")]
    pub final_text: String,
    pub pending: String,
}

/// The transcript being recorded, if any. The engine adds confirmed words to it.
pub type Recording = Arc<Mutex<Option<Transcript>>>;

pub fn spawn(data_dir: PathBuf, paused: Arc<AtomicBool>, recording: Recording, emit: impl Fn(Captions) + Send + 'static) {
    std::thread::spawn(move || {
        if let Err(e) = run(&data_dir, &paused, &recording, &emit) {
            eprintln!("engine error: {e:#}");
            emit(Captions { final_text: String::new(), pending: format!("Ошибка: {e:#}") });
        }
    });
}

fn status(emit: &impl Fn(Captions), text: impl Into<String>) {
    emit(Captions { final_text: String::new(), pending: text.into() });
}

fn run(data_dir: &std::path::Path, paused: &AtomicBool, recording: &Recording, emit: &impl Fn(Captions)) -> Result<()> {
    status(emit, "Загружаю распознавание речи…");
    let mut last_pct = u64::MAX;
    let dir = model::ensure(data_dir, |done, total| {
        let pct = done * 100 / total.max(1);
        if pct != last_pct {
            last_pct = pct;
            status(emit, format!("Первый запуск: скачиваю модель распознавания речи… {pct}%"));
        }
    })?;
    status(emit, "Загружаю распознавание речи…");
    let env = ort::init().with_name("zaya-speech").build()?;
    let mut transcriber = StreamingTranscriber::new(Parakeet::load(&env, &dir)?, Vad::new(&env)?);

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let capture = audio::start(tx)?;
    eprintln!("capturing: {}", capture.device);

    let mut captions = Captions { final_text: String::new(), pending: "Субтитры включены — ждём речь…".into() };
    emit(captions.clone());
    let mut last_change = Instant::now();
    let mut fresh = 0usize;
    let (mut was_hidden, mut was_idle) = (false, false);
    // ZAYA_DEBUG=1: log audio gaps and every recognition pass to stderr.
    let debug = std::env::var_os("ZAYA_DEBUG").is_some();
    let started = Instant::now();
    let mut last_audio = Instant::now();

    loop {
        let mut chunk = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(c) => c,
            Err(mpsc::RecvTimeoutError::Timeout) => Vec::new(),
            Err(mpsc::RecvTimeoutError::Disconnected) => anyhow::bail!("audio stream stopped"),
        };
        while let Ok(more) = rx.try_recv() {
            chunk.extend(more);
        }
        if debug && !chunk.is_empty() {
            let gap = last_audio.elapsed().as_secs_f64();
            if gap > 0.3 {
                eprintln!("{:8.2} audio gap {gap:.2}s", started.elapsed().as_secs_f64());
            }
            last_audio = Instant::now();
        }
        if last_change.elapsed() > CLEAR_AFTER && !(captions.final_text.is_empty() && captions.pending.is_empty()) {
            captions = Captions::default();
            emit(captions.clone());
        }
        // Captions switched off: hide them right away. Speech is still recognized while a recording
        // is running; otherwise listening stops and the unfinished phrase is forgotten, so that it
        // does not get glued to the speech heard after resuming.
        let hidden = paused.load(Ordering::Relaxed);
        if hidden && !was_hidden {
            captions = Captions::default();
            emit(captions.clone());
        }
        was_hidden = hidden;
        if hidden && recording.lock().unwrap().is_none() {
            if !was_idle {
                was_idle = true;
                transcriber.reset();
                fresh = 0;
            }
            continue;
        }
        was_idle = false;
        if chunk.is_empty() {
            continue;
        }
        transcriber.feed(&chunk)?;
        fresh += chunk.len();
        if (fresh as f64) < MIN_STEP * SAMPLE_RATE as f64 {
            continue;
        }
        fresh = 0;
        let t = Instant::now();
        let upd = transcriber.process()?;
        if debug {
            let rms = (chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len() as f32).sqrt();
            eprintln!(
                "{:8.2} pass {:.3}s buf {:.1}s rms {rms:.4} | {} | {}",
                started.elapsed().as_secs_f64(),
                t.elapsed().as_secs_f64(),
                transcriber.buffered(),
                upd.as_ref().map_or(String::new(), |u| u.committed.iter().map(|w| w.text.as_str()).collect()),
                upd.as_ref().map_or(String::new(), |u| u.pending.iter().map(|w| w.text.as_str()).collect()),
            );
        }
        if let Some(upd) = upd {
            if let Some(transcript) = recording.lock().unwrap().as_mut() {
                transcript.push(&upd.committed, &upd.pending);
            }
            if !hidden && apply(&mut captions, &upd, last_change.elapsed() > CLEAR_AFTER) {
                last_change = Instant::now();
                emit(captions.clone());
            }
        }
    }
}

fn apply(captions: &mut Captions, upd: &Update, expired: bool) -> bool {
    if upd.committed.is_empty() && upd.pending.is_empty() && captions.pending.is_empty() {
        return false;
    }
    if expired {
        captions.final_text.clear();
    }
    captions.final_text.extend(upd.committed.iter().map(|w| w.text.as_str()));
    // Trim rarely and in one go, at a word boundary: the page only appends new text as long as the
    // old text stays a prefix, and redraws everything otherwise.
    if captions.final_text.chars().count() > MAX_CHARS {
        let keep: String = captions.final_text.chars().skip(MAX_CHARS / 2).collect();
        captions.final_text = keep.find(' ').map_or(keep.clone(), |i| keep[i..].to_string());
    }
    captions.pending = upd.pending.iter().map(|w| w.text.as_str()).collect();
    true
}

pub fn paused_flag() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}
