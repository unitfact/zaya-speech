"""Turns a non-streaming ASR model into a streaming one.

The audio buffer is re-transcribed every few hundred milliseconds. A word is committed
(shown as final) when two consecutive hypotheses agree on it (LocalAgreement-2) and
it is not the last word of the hypothesis (its punctuation may still change), or when
the VAD sees a clear pause. Uncommitted words are shown as "pending" right away, so
the viewer sees text with minimal delay.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .asr import SAMPLE_RATE, Word


class Vad:
    def __init__(self, threshold: float = 0.5):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._get = get_speech_timestamps
        self._opts = VadOptions(
            threshold=threshold,
            min_speech_duration_ms=150,
            min_silence_duration_ms=250,
            speech_pad_ms=100,
        )

    def speech(self, audio: np.ndarray) -> list[tuple[float, float]]:
        if len(audio) == 0 or np.abs(audio).max() < 1e-4:
            return []
        return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in self._get(audio, self._opts)]


@dataclass
class Update:
    committed: list[Word] = field(default_factory=list)  # newly finalized words
    pending: list[Word] = field(default_factory=list)  # current unconfirmed tail
    endpoint: bool = False  # the speaker paused


def _norm(text: str) -> str:
    return re.sub(r"\W", "", text.lower()).replace("ё", "е")


class StreamingTranscriber:
    def __init__(
        self,
        asr,
        vad: Vad,
        max_buffer: float = 8.0,
        hard_buffer: float = 14.0,
        endpoint_silence: float = 0.8,
    ):
        self.asr = asr
        self.vad = vad
        self.max_buffer = max_buffer
        self.hard_buffer = hard_buffer
        self.endpoint_silence = endpoint_silence
        self.audio = np.zeros(0, np.float32)
        self.offset = 0.0  # absolute time of self.audio[0]
        self.committed: list[Word] = []  # recent committed words (tail only)
        self.pending: list[Word] = []
        self.last_end = 0.0  # absolute end time of the last committed word
        self.last_start = -1.0  # absolute start time of the last committed word

    @property
    def duration(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    def feed(self, chunk: np.ndarray) -> None:
        self.audio = np.concatenate([self.audio, chunk])

    def process(self) -> Update | None:
        dur = self.duration
        if dur < 0.3:
            return None

        speech = self.vad.speech(self.audio)
        if not speech:
            # Silence: finalize whatever is pending and drop the audio.
            upd = Update(committed=self._commit(self.pending), endpoint=bool(self.pending))
            self.pending = []
            self._trim_to(self.offset + dur - 0.5)
            return upd if upd.committed else None

        endpoint = dur - speech[-1][1] >= self.endpoint_silence
        hyp = self._transcribe()

        if endpoint:
            commit, self.pending = hyp, []
        else:
            k = 0
            while k < min(len(hyp), len(self.pending)) and _norm(hyp[k].text) == _norm(self.pending[k].text):
                k += 1
            k = min(k, len(hyp) - 1)
            commit, self.pending = hyp[:k], hyp[k:]
            if dur > self.hard_buffer and not commit:
                # Unstable hypothesis for too long: force-commit all but the last second.
                limit = self.offset + dur - 1.0
                commit = [w for w in hyp if w.end <= limit]
                self.pending = hyp[len(commit):]

        committed = self._commit(commit)
        if endpoint:
            self._trim_to(self.offset + speech[-1][1])
        elif self.duration > self.max_buffer:
            # Prefer cutting after a finished sentence so the model keeps phrase context.
            cut = next((w.end for w in reversed(self.committed)
                        if w.end > self.offset and w.text.rstrip()[-1:] in ".?!"), None)
            if cut is None and self.duration > self.hard_buffer and self.last_end > self.offset:
                cut = self.last_end
            if cut is not None:
                self._trim_to(cut)
        return Update(committed, list(self.pending), endpoint)

    def _transcribe(self) -> list[Word]:
        prompt = "".join(w.text for w in self.committed[-40:]).strip()
        words = [w.shifted(self.offset) for w in self.asr.transcribe(self.audio, prompt)]
        # Drop words already committed in previous iterations. Timestamps jitter between
        # passes, so filter generously and remove re-recognized words by text below.
        words = [w for w in words if w.start > self.last_start + 0.04]
        if words and self.committed and words[0].start < self.last_end + 1.0:
            # Compare as joined strings: "real-time" vs "real time" must match too.
            tail = [_norm(w.text) for w in self.committed[-5:]]
            head = [_norm(w.text) for w in words[:6]]
            drop = next((m for n in range(len(tail), 0, -1) for m in range(len(head), 0, -1)
                         if "".join(tail[-n:]) == "".join(head[:m])), 0)
            words = words[drop:]
        return words

    def _commit(self, words: list[Word]) -> list[Word]:
        if words:
            self.committed = (self.committed + words)[-60:]
            self.last_end = max(self.last_end, words[-1].end)
            self.last_start = max(self.last_start, words[-1].start)
        return words

    def _trim_to(self, t: float) -> None:
        n = int((t - self.offset) * SAMPLE_RATE)
        if n > 0:
            n = min(n, len(self.audio))
            self.audio = self.audio[n:]
            self.offset += n / SAMPLE_RATE
