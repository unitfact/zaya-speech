//! Recording of the caption text into a plain text file: what the viewer saw, without timestamps.

use crate::asr::Word;

/// A pause in speech longer than this starts a new paragraph.
const PARAGRAPH_PAUSE: f64 = 2.0;

#[derive(Default)]
pub struct Transcript {
    text: String,
    last_end: Option<f64>,
    /// Unconfirmed tail of the latest update; it goes into the file if recording stops now.
    pending: String,
}

impl Transcript {
    /// Adds newly confirmed words, in the order they were spoken, and the current unconfirmed tail.
    pub fn push(&mut self, words: &[Word], pending: &[Word]) {
        self.pending = pending.iter().map(|w| w.text.as_str()).collect();
        for w in words {
            let new_paragraph = self.last_end.is_some_and(|end| w.start - end > PARAGRAPH_PAUSE);
            self.append(&w.text, new_paragraph);
            self.last_end = Some(w.end);
        }
    }

    /// The whole text, with the still unconfirmed tail at the moment recording stopped.
    pub fn finish(mut self) -> String {
        let pending = std::mem::take(&mut self.pending);
        self.append(&pending, false);
        let mut text = self.text.trim().to_string();
        if !text.is_empty() {
            text.push('\n');
        }
        text
    }

    fn append(&mut self, piece: &str, new_paragraph: bool) {
        if self.text.is_empty() || new_paragraph {
            if !self.text.is_empty() {
                self.text.push_str("\n\n");
            }
            self.text.push_str(piece.trim_start());
        } else {
            self.text.push_str(piece);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(start: f64, text: &str) -> Word {
        Word { start, end: start + 0.3, text: text.into() }
    }

    #[test]
    fn joins_words_and_splits_paragraphs_on_long_pauses() {
        let mut t = Transcript::default();
        t.push(&[word(0.0, " Привет,"), word(0.4, " мир.")], &[word(5.0, " Второй")]);
        t.push(&[word(5.0, " Второй"), word(5.4, " абзац")], &[word(5.8, " здесь.")]);
        assert_eq!(t.finish(), "Привет, мир.\n\nВторой абзац здесь.\n");
    }

    #[test]
    fn empty_recording_is_empty() {
        assert_eq!(Transcript::default().finish(), "");
    }
}
