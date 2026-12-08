//! System audio capture: an input stream opened on the default *output* device records what the
//! computer plays (WASAPI loopback on Windows, Core Audio process tap on macOS 14.6+).

use std::sync::mpsc::Sender;

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, SizedSample, Stream};

use crate::asr::SAMPLE_RATE;

pub struct Capture {
    _stream: Stream,
    pub device: String,
}

pub fn start(tx: Sender<Vec<f32>>) -> Result<Capture> {
    let host = cpal::default_host();
    let device = host.default_output_device().context("no audio output device")?;
    let name = device.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "?".into());
    let config = device.default_output_config()?;
    let channels = config.channels() as usize;
    let rate = config.sample_rate();
    let stream = match config.sample_format() {
        SampleFormat::F32 => build::<f32>(&device, config.into(), channels, rate, tx, |s| s),
        SampleFormat::I16 => build::<i16>(&device, config.into(), channels, rate, tx, |s| s as f32 / 32768.0),
        SampleFormat::I32 => build::<i32>(&device, config.into(), channels, rate, tx, |s| s as f32 / 2147483648.0),
        f => Err(anyhow!("unsupported sample format {f}")),
    }?;
    stream.play()?;
    Ok(Capture { _stream: stream, device: name })
}

fn build<T: SizedSample + Send + 'static>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    rate: u32,
    tx: Sender<Vec<f32>>,
    to_f32: fn(T) -> f32,
) -> Result<Stream> {
    let mut resampler = Resampler::new(rate as f64, SAMPLE_RATE as f64);
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &_| {
            // A panic must not cross into the audio driver: that aborts the whole app.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|frame| frame.iter().map(|&s| to_f32(s)).sum::<f32>() / channels as f32)
                    .collect();
                resampler.process(&mono)
            }));
            match result {
                Ok(out) if !out.is_empty() => {
                    let _ = tx.send(out);
                }
                Ok(_) => {}
                Err(_) => eprintln!("audio callback panicked; chunk dropped"),
            }
        },
        |err| eprintln!("audio stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

/// Streaming resampler: windowed-sinc low-pass FIR, then linear interpolation.
pub struct Resampler {
    step: f64,
    taps: Vec<f32>,
    history: Vec<f32>,
    filtered: Vec<f32>,
    pos: f64,
}

impl Resampler {
    pub fn new(in_rate: f64, out_rate: f64) -> Self {
        let n = 63;
        let cutoff = (0.45 * out_rate / in_rate).min(0.5);
        let mut taps: Vec<f32> = (0..n)
            .map(|i| {
                let x = i as f64 - (n - 1) as f64 / 2.0;
                let sinc = if x == 0.0 { 2.0 * cutoff } else { (2.0 * std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * x) };
                let window = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()
                    + 0.08 * (4.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos();
                (sinc * window) as f32
            })
            .collect();
        let sum: f32 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        Self { step: in_rate / out_rate, taps, history: vec![0.0; n - 1], filtered: Vec::new(), pos: 0.0 }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if (self.step - 1.0).abs() < 1e-9 {
            return input.to_vec();
        }
        self.history.extend_from_slice(input);
        let n = self.taps.len();
        for win in self.history.windows(n) {
            self.filtered.push(win.iter().zip(&self.taps).map(|(a, b)| a * b).sum());
        }
        self.history.drain(..self.history.len() - (n - 1));

        let mut out = Vec::with_capacity((self.filtered.len() as f64 / self.step) as usize + 1);
        while self.pos + 1.0 < self.filtered.len() as f64 {
            let i = self.pos as usize;
            let frac = (self.pos - i as f64) as f32;
            out.push(self.filtered[i] * (1.0 - frac) + self.filtered[i + 1] * frac);
            self.pos += self.step;
        }
        // `pos` may point past the samples we have; the remainder carries over to the next call.
        let consumed = (self.pos as usize).min(self.filtered.len());
        self.filtered.drain(..consumed);
        self.pos -= consumed as f64;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Resampler;

    #[test]
    fn output_length_matches_ratio_with_odd_chunks() {
        for in_rate in [44_100.0, 48_000.0, 96_000.0] {
            let mut r = Resampler::new(in_rate, 16_000.0);
            let total_in = in_rate as usize * 3;
            let signal: Vec<f32> = (0..total_in).map(|i| (i as f32 * 0.01).sin()).collect();
            let mut out = 0;
            for chunk in signal.chunks(441).chain(signal.chunks(1).take(0)) {
                out += r.process(chunk).len();
            }
            let expected = 16_000 * 3;
            assert!((out as i64 - expected as i64).abs() < 100, "{in_rate}: {out} vs {expected}");
        }
    }

    #[test]
    fn tiny_chunks_do_not_panic() {
        let mut r = Resampler::new(48_000.0, 16_000.0);
        for n in [1, 2, 5, 512, 1, 7, 480] {
            r.process(&vec![0.5; n]);
        }
    }

    #[test]
    fn low_tone_passes_high_tone_is_filtered() {
        let rms = |in_rate: f64, freq: f64| {
            let mut r = Resampler::new(in_rate, 16_000.0);
            let x: Vec<f32> = (0..in_rate as usize).map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / in_rate).sin() as f32).collect();
            let y = r.process(&x);
            let y = &y[200..y.len() - 200];
            (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt()
        };
        assert!(rms(48_000.0, 1_000.0) > 0.6);
        assert!(rms(48_000.0, 12_000.0) < 0.05);
    }
}
