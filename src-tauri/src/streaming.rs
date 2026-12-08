//! Turns the non-streaming Parakeet model into a streaming one.
//!
//! The audio buffer is re-transcribed every few hundred milliseconds. A word is committed
//! (shown as final) when two consecutive hypotheses agree on it (LocalAgreement-2) and it is not
//! the last word of the hypothesis (its punctuation may still change), or when the VAD sees a
//! clear pause. Uncommitted words are shown as "pending" right away, so the viewer sees text with
//! minimal delay.

use anyhow::Result;

use crate::asr::{Parakeet, Word, SAMPLE_RATE};
use crate::vad::Vad;

const MAX_BUFFER: f64 = 8.0;
const HARD_BUFFER: f64 = 14.0;
const ENDPOINT_SILENCE: f64 = 0.8;

#[derive(Default)]
pub struct Update {
    pub committed: Vec<Word>, // newly finalized words
    pub pending: Vec<Word>,   // current unconfirmed tail
}

pub struct StreamingTranscriber {
    asr: Parakeet,
    vad: Vad,
    audio: Vec<f32>,
    offset: f64, // stream time of audio[0]
    committed: Vec<Word>, // recent committed words (tail only)
    pending: Vec<Word>,
    last_end: f64,
    last_start: f64,
}

fn norm(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .map(|c| if c == 'ё' { 'е' } else { c })
        .collect()
}

impl StreamingTranscriber {
    pub fn new(asr: Parakeet, vad: Vad) -> Self {
        Self {
            asr,
            vad,
            audio: Vec::new(),
            offset: 0.0,
            committed: Vec::new(),
            pending: Vec::new(),
            last_end: 0.0,
            last_start: -1.0,
        }
    }

    fn duration(&self) -> f64 {
        self.audio.len() as f64 / SAMPLE_RATE as f64
    }

    /// Drops the buffered audio and the unconfirmed words, e.g. on pause. Stream time continues
    /// from the end of the dropped audio, so the VAD stays in sync.
    pub fn reset(&mut self) {
        self.offset += self.duration();
        self.audio.clear();
        self.pending.clear();
        self.vad.forget_before(self.offset);
    }

    /// Seconds of audio currently held for re-transcription.
    pub fn buffered(&self) -> f64 {
        self.duration()
    }

    pub fn feed(&mut self, chunk: &[f32]) -> Result<()> {
        self.audio.extend_from_slice(chunk);
        self.vad.push(chunk)
    }

    pub fn process(&mut self) -> Result<Option<Update>> {
        let dur = self.duration();
        if dur < 0.3 {
            return Ok(None);
        }

        if !self.vad.has_speech_since(self.offset) {
            // Silence: finalize whatever is pending and drop the audio.
            let pending = std::mem::take(&mut self.pending);
            let committed = self.commit(pending);
            self.trim_to(self.offset + dur - 0.5);
            return Ok((!committed.is_empty()).then(|| Update { committed, pending: Vec::new() }));
        }

        let speech_end = self.vad.last_speech_end(self.offset).unwrap_or(self.offset + dur);
        let endpoint = self.vad.scored_until() - speech_end >= ENDPOINT_SILENCE;
        let hyp = self.transcribe()?;

        let commit = if endpoint {
            self.pending.clear();
            hyp
        } else {
            let mut k = hyp
                .iter()
                .zip(&self.pending)
                .take_while(|(a, b)| norm(&a.text) == norm(&b.text))
                .count();
            k = k.min(hyp.len().saturating_sub(1));
            if dur > HARD_BUFFER && k == 0 {
                // Unstable hypothesis for too long: force-commit all but the last second.
                let limit = self.offset + dur - 1.0;
                k = hyp.iter().take_while(|w| w.end <= limit).count();
            }
            let mut hyp = hyp;
            self.pending = hyp.split_off(k);
            hyp
        };

        let committed = self.commit(commit);
        if endpoint {
            self.trim_to(speech_end);
        } else if self.duration() > MAX_BUFFER {
            // Prefer cutting after a finished sentence so the model keeps phrase context.
            let sentence_end = self
                .committed
                .iter()
                .rev()
                .find(|w| w.end > self.offset && w.text.trim_end().ends_with(['.', '?', '!']))
                .map(|w| w.end);
            let cut = sentence_end.or_else(|| {
                (self.duration() > HARD_BUFFER && self.last_end > self.offset).then_some(self.last_end)
            });
            if let Some(t) = cut {
                self.trim_to(t);
            }
        }
        Ok(Some(Update { committed, pending: self.pending.clone() }))
    }

    fn transcribe(&mut self) -> Result<Vec<Word>> {
        let offset = self.offset;
        let mut words: Vec<Word> = self.asr.transcribe(&self.audio)?.iter().map(|w| w.shifted(offset)).collect();
        // Drop words already committed in previous passes. Timestamps jitter between passes, so
        // filter generously and remove re-recognized words by text below.
        words.retain(|w| w.start > self.last_start + 0.04);
        if let (Some(first), false) = (words.first(), self.committed.is_empty()) {
            if first.start < self.last_end + 1.0 {
                // Compare as joined strings: "real-time" vs "real time" must match too.
                let tail: Vec<String> = self.committed.iter().rev().take(5).rev().map(|w| norm(&w.text)).collect();
                let head: Vec<String> = words.iter().take(6).map(|w| norm(&w.text)).collect();
                let drop = (1..=tail.len())
                    .rev()
                    .flat_map(|n| (1..=head.len()).rev().map(move |m| (n, m)))
                    .find(|&(n, m)| tail[tail.len() - n..].concat() == head[..m].concat())
                    .map_or(0, |(_, m)| m);
                words.drain(..drop);
            }
        }
        // The model sometimes revises a word after it was committed ("Главное" -> "Главная"): a word
        // starting where the last committed one started, with the same stem, is that word again.
        if let (Some(first), Some(last)) = (words.first(), self.committed.last()) {
            let (a, b) = (norm(&first.text), norm(&last.text));
            let stem = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
            if first.start - last.start < 0.3 && stem >= 3 && stem * 2 >= a.chars().count().min(b.chars().count()) {
                words.remove(0);
            }
        }
        Ok(words)
    }

    fn commit(&mut self, words: Vec<Word>) -> Vec<Word> {
        if let Some(last) = words.last() {
            self.last_end = self.last_end.max(last.end);
            self.last_start = self.last_start.max(last.start);
            self.committed.extend(words.iter().cloned());
            let excess = self.committed.len().saturating_sub(60);
            self.committed.drain(..excess);
        }
        words
    }

    fn trim_to(&mut self, t: f64) {
        let n = (((t - self.offset) * SAMPLE_RATE as f64) as isize).max(0) as usize;
        let n = n.min(self.audio.len());
        if n > 0 {
            self.audio.drain(..n);
            self.offset += n as f64 / SAMPLE_RATE as f64;
            self.vad.forget_before(self.offset);
        }
    }
}
