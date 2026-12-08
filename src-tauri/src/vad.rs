//! Silero VAD v6, run incrementally: every 32 ms frame is scored once, the recurrent state is
//! carried between calls.

use anyhow::Result;
use ort::{environment::Environment, session::Session, value::Tensor};

use crate::{asr::SAMPLE_RATE, onnx};

const FRAME: usize = 512;
const CONTEXT: usize = 64;
const SPEECH: f32 = 0.5; // probability that starts speech
const SILENCE: f32 = 0.35; // probability below which a frame counts as silence
const FRAME_SECONDS: f64 = FRAME as f64 / SAMPLE_RATE as f64;

pub struct Vad {
    session: Session,
    h: Vec<f32>,
    c: Vec<f32>,
    context: Vec<f32>,
    pending: Vec<f32>,
    probs: Vec<f32>, // one per frame since `first_frame`
    first_frame: usize,
}

impl Vad {
    pub fn new(env: &Environment) -> Result<Self> {
        Ok(Self {
            session: onnx::session_from_memory(env, include_bytes!("../assets/silero_vad_v6.onnx"), 1)?,
            h: vec![0.0; 128],
            c: vec![0.0; 128],
            context: vec![0.0; CONTEXT],
            pending: Vec::new(),
            probs: Vec::new(),
            first_frame: 0,
        })
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<()> {
        self.pending.extend_from_slice(samples);
        let n = self.pending.len() / FRAME;
        if n == 0 {
            return Ok(());
        }
        let mut input = Vec::with_capacity(n * (FRAME + CONTEXT));
        for chunk in self.pending[..n * FRAME].chunks(FRAME) {
            input.extend_from_slice(&self.context);
            input.extend_from_slice(chunk);
            self.context.copy_from_slice(&chunk[FRAME - CONTEXT..]);
        }
        self.pending.drain(..n * FRAME);
        let out = self.session.run(ort::inputs! {
            "input" => Tensor::from_array((vec![n as i64, (FRAME + CONTEXT) as i64], input))?,
            "h" => Tensor::from_array((vec![1i64, 1, 128], self.h.clone()))?,
            "c" => Tensor::from_array((vec![1i64, 1, 128], self.c.clone()))?,
        })?;
        self.probs.extend_from_slice(out["speech_probs"].try_extract_tensor::<f32>()?.1);
        self.h.copy_from_slice(out["hn"].try_extract_tensor::<f32>()?.1);
        self.c.copy_from_slice(out["cn"].try_extract_tensor::<f32>()?.1);
        Ok(())
    }

    /// Time (stream seconds) up to which audio has been scored.
    pub fn scored_until(&self) -> f64 {
        (self.first_frame + self.probs.len()) as f64 * FRAME_SECONDS
    }

    fn frames_from(&self, t: f64) -> impl Iterator<Item = (usize, f32)> + '_ {
        let start = ((t / FRAME_SECONDS) as usize).saturating_sub(self.first_frame);
        self.probs.iter().copied().enumerate().skip(start).map(move |(i, p)| (i + self.first_frame, p))
    }

    pub fn has_speech_since(&self, t: f64) -> bool {
        self.frames_from(t).any(|(_, p)| p >= SPEECH)
    }

    /// End time of the last frame that is still speech (with 100 ms padding), if any after `t`.
    pub fn last_speech_end(&self, t: f64) -> Option<f64> {
        self.frames_from(t)
            .filter(|&(_, p)| p >= SILENCE)
            .last()
            .map(|(i, _)| ((i + 1) as f64 * FRAME_SECONDS + 0.1).min(self.scored_until()))
    }

    /// Forget scores before `t` (stream seconds).
    pub fn forget_before(&mut self, t: f64) {
        let frame = (t / FRAME_SECONDS) as usize;
        if frame > self.first_frame {
            let n = (frame - self.first_frame).min(self.probs.len());
            self.probs.drain(..n);
            self.first_frame += n;
        }
    }
}
