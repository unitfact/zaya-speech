//! NVIDIA Parakeet TDT 0.6B v3 (int8 ONNX): Russian, English and 23 more European languages,
//! with punctuation and per-token timestamps. Port of the onnx-asr implementation.

use std::path::Path;

use anyhow::{Context, Result};
use ort::{environment::Environment, session::Session, value::Tensor};

use crate::onnx;

pub const SAMPLE_RATE: usize = 16_000;
const FRAME_SECONDS: f64 = 0.08; // 10 ms window step x 8 subsampling
const MAX_TOKENS_PER_STEP: usize = 10;

#[derive(Clone, Debug)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    /// Includes the leading space when the word starts a new token sequence.
    pub text: String,
}

impl Word {
    pub fn shifted(&self, dt: f64) -> Word {
        Word { start: self.start + dt, end: self.end + dt, text: self.text.clone() }
    }
}

pub struct Parakeet {
    preprocessor: Session,
    encoder: Session,
    decoder: Session,
    vocab: Vec<String>,
    blank: usize,
}

impl Parakeet {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        let vocab_text = std::fs::read_to_string(dir.join("vocab.txt")).context("vocab.txt")?;
        let mut vocab = Vec::new();
        for line in vocab_text.lines() {
            let (token, id) = line.rsplit_once(' ').context("bad vocab line")?;
            let id: usize = id.parse()?;
            if vocab.len() <= id {
                vocab.resize(id + 1, String::new());
            }
            vocab[id] = token.replace('\u{2581}', " ");
        }
        let blank = vocab.iter().position(|t| t == "<blk>").context("no <blk> token")?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let mut asr = Self {
            preprocessor: onnx::session_from_memory(env, include_bytes!("../assets/nemo128.onnx"), 1)?,
            encoder: onnx::session_from_file(env, &dir.join("encoder-model.int8.onnx"), threads)?,
            decoder: onnx::session_from_file(env, &dir.join("decoder_joint-model.int8.onnx"), 1)?,
            vocab,
            blank,
        };
        asr.transcribe(&vec![0.0; SAMPLE_RATE])?; // warm-up
        Ok(asr)
    }

    pub fn transcribe(&mut self, audio: &[f32]) -> Result<Vec<Word>> {
        let n = audio.len() as i64;
        let out = self.preprocessor.run(ort::inputs! {
            "waveforms" => Tensor::from_array((vec![1i64, n], audio.to_vec()))?,
            "waveforms_lens" => Tensor::from_array((vec![1i64], vec![n]))?,
        })?;
        let (shape, features) = out["features"].try_extract_tensor::<f32>()?;
        let features_shape = shape.to_vec();
        let features = features.to_vec();
        let features_lens = out["features_lens"].try_extract_tensor::<i64>()?.1.to_vec();
        drop(out);

        let out = self.encoder.run(ort::inputs! {
            "audio_signal" => Tensor::from_array((features_shape, features))?,
            "length" => Tensor::from_array((vec![1i64], features_lens))?,
        })?;
        let (shape, enc) = out["outputs"].try_extract_tensor::<f32>()?;
        let (dim, frames) = (shape[1] as usize, shape[2] as usize);
        let enc = enc.to_vec();
        let enc_len = (out["encoded_lengths"].try_extract_tensor::<i64>()?.1[0] as usize).min(frames);
        drop(out);

        let (ids, steps) = self.decode(&enc, dim, frames, enc_len)?;
        let tokens: Vec<&str> = ids.iter().map(|&i| self.vocab[i].as_str()).collect();
        let stamps: Vec<f64> = steps.iter().map(|&t| t as f64 * FRAME_SECONDS).collect();
        Ok(tokens_to_words(&tokens, &stamps, audio.len() as f64 / SAMPLE_RATE as f64))
    }

    /// Greedy TDT decoding: at each encoder frame the joint network predicts a token and how many
    /// frames to skip.
    fn decode(&mut self, enc: &[f32], dim: usize, frames: usize, len: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        let vocab_size = self.vocab.len();
        let mut state1 = vec![0f32; 2 * 640];
        let mut state2 = vec![0f32; 2 * 640];
        let mut tokens = Vec::new();
        let mut stamps = Vec::new();
        let mut frame = vec![0f32; dim];
        let (mut t, mut emitted) = (0usize, 0usize);
        while t < len {
            for (c, v) in frame.iter_mut().enumerate() {
                *v = enc[c * frames + t];
            }
            let prev = tokens.last().copied().unwrap_or(self.blank) as i32;
            let out = self.decoder.run(ort::inputs! {
                "encoder_outputs" => Tensor::from_array((vec![1i64, dim as i64, 1], frame.clone()))?,
                "targets" => Tensor::from_array((vec![1i64, 1], vec![prev]))?,
                "target_length" => Tensor::from_array((vec![1i64], vec![1i32]))?,
                "input_states_1" => Tensor::from_array((vec![2i64, 1, 640], state1.clone()))?,
                "input_states_2" => Tensor::from_array((vec![2i64, 1, 640], state2.clone()))?,
            })?;
            let logits = out["outputs"].try_extract_tensor::<f32>()?.1;
            let token = argmax(&logits[..vocab_size]);
            let step = argmax(&logits[vocab_size..]);
            if token != self.blank {
                state1.copy_from_slice(out["output_states_1"].try_extract_tensor::<f32>()?.1);
                state2.copy_from_slice(out["output_states_2"].try_extract_tensor::<f32>()?.1);
                tokens.push(token);
                stamps.push(t);
                emitted += 1;
            }
            if step > 0 {
                t += step;
                emitted = 0;
            } else if token == self.blank || emitted == MAX_TOKENS_PER_STEP {
                t += 1;
                emitted = 0;
            }
        }
        Ok((tokens, stamps))
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |best, (i, &x)| if x > v[best] { i } else { best })
}

fn tokens_to_words(tokens: &[&str], stamps: &[f64], duration: f64) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut last_tok: Vec<usize> = Vec::new();
    for (i, tok) in tokens.iter().enumerate() {
        if tok.starts_with(' ') || words.is_empty() {
            words.push(Word { start: stamps[i], end: stamps[i], text: tok.to_string() });
            last_tok.push(i);
        } else {
            words.last_mut().unwrap().text.push_str(tok);
            *last_tok.last_mut().unwrap() = i;
        }
    }
    for (w, &i) in words.iter_mut().zip(&last_tok) {
        w.end = if i + 1 < stamps.len() { stamps[i + 1] } else { duration.min(stamps[i] + 0.3) };
    }
    words
}
