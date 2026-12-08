//! Streams a 16-bit PCM WAV file through the recognizer in real time and reports latency.
//!
//!     cargo run --release --example file -- talk.wav

use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use zaya_speech_lib::asr::{Parakeet, SAMPLE_RATE};
use zaya_speech_lib::audio::Resampler;
use zaya_speech_lib::streaming::StreamingTranscriber;
use zaya_speech_lib::vad::Vad;
use zaya_speech_lib::model;

fn read_wav(path: &str) -> Result<Vec<f32>> {
    let data = std::fs::read(path)?;
    let (mut pos, mut channels, mut rate, mut samples) = (12, 1usize, 16000u32, None);
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into()?) as usize;
        let body = &data[pos + 8..(pos + 8 + len).min(data.len())];
        match id {
            b"fmt " => {
                if u16::from_le_bytes([body[14], body[15]]) != 16 {
                    bail!("only 16-bit PCM is supported");
                }
                channels = u16::from_le_bytes([body[2], body[3]]) as usize;
                rate = u32::from_le_bytes(body[4..8].try_into()?);
            }
            b"data" => samples = Some(body),
            _ => {}
        }
        pos += 8 + len + (len & 1);
    }
    let pcm: Vec<f32> = samples
        .context("no data chunk")?
        .chunks_exact(2 * channels)
        .map(|f| f.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).sum::<f32>() / channels as f32)
        .collect();
    Ok(Resampler::new(rate as f64, SAMPLE_RATE as f64).process(&pcm))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("usage: file <talk.wav>")?;
    let mut audio = read_wav(&path)?;
    audio.extend(vec![0.0; SAMPLE_RATE * 2]); // trailing silence finalizes the last phrase

    let t = Instant::now();
    let dir = model::ensure(&std::env::temp_dir().join("zaya-speech-models"), |d, n| eprint!("\r{}%", d * 100 / n))?;
    let env = ort::init().with_name("zaya-speech").build()?;
    let mut tr = StreamingTranscriber::new(Parakeet::load(&env, &dir)?, Vad::new(&env)?);
    eprintln!("Модель загружена за {:.1} с", t.elapsed().as_secs_f64());

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let step = SAMPLE_RATE / 20;
    let chunks: Vec<Vec<f32>> = audio.chunks(step).map(|c| c.to_vec()).collect();
    std::thread::spawn(move || {
        let t0 = Instant::now();
        for (i, c) in chunks.into_iter().enumerate() {
            tx.send(c).ok();
            let due = Duration::from_secs_f64((i + 1) as f64 * step as f64 / SAMPLE_RATE as f64);
            if let Some(d) = due.checked_sub(t0.elapsed()) {
                std::thread::sleep(d);
            }
        }
    });

    let (mut received, mut fresh) = (0usize, 0usize);
    let (mut lags, mut pending_lags, mut busy) = (Vec::new(), Vec::new(), Vec::new());
    while let Ok(mut chunk) = rx.recv() {
        while let Ok(more) = rx.try_recv() {
            chunk.extend(more);
        }
        received += chunk.len();
        fresh += chunk.len();
        tr.feed(&chunk)?;
        if fresh < SAMPLE_RATE / 4 {
            continue;
        }
        fresh = 0;
        let t = Instant::now();
        let upd = tr.process()?;
        busy.push(t.elapsed().as_secs_f64());
        let now = received as f64 / SAMPLE_RATE as f64;
        if let Some(upd) = upd {
            for w in &upd.committed {
                lags.push(now - w.end);
                print!("{}", w.text);
            }
            if let Some(w) = upd.pending.last() {
                pending_lags.push(now - w.end);
            }
            use std::io::Write;
            std::io::stdout().flush().ok();
        }
    }
    println!();
    if !lags.is_empty() {
        let p90 = { let mut l = lags.clone(); l.sort_by(|a, b| a.partial_cmp(b).unwrap()); l[l.len() * 9 / 10] };
        println!("\nЗадержка финального текста: медиана {:.2} с, 90% {:.2} с", median(&mut lags), p90);
    }
    if !pending_lags.is_empty() {
        println!("Задержка предварительного текста: медиана {:.2} с", median(&mut pending_lags));
    }
    println!("Время одного прохода распознавания: медиана {:.3} с", median(&mut busy));
    Ok(())
}
