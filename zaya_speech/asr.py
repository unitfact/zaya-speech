"""Speech recognition backends. Each returns a list of Words with times relative to the audio start."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class Word:
    start: float
    end: float
    text: str  # includes the leading space when the word starts a new token

    def shifted(self, dt: float) -> "Word":
        return Word(self.start + dt, self.end + dt, self.text)


class ParakeetASR:
    """NVIDIA Parakeet TDT 0.6B v3 via onnx-asr: Russian + English (+23 EU languages), punctuation, very fast on CPU."""

    name = "parakeet"

    def __init__(self, quantization: str | None = "int8", providers: list[str] | None = None):
        import onnx_asr

        self.model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v3",
            quantization=quantization,
            providers=providers or ["CPUExecutionProvider"],
        ).with_timestamps()
        self.transcribe(np.zeros(SAMPLE_RATE, np.float32))  # warm-up

    def transcribe(self, audio: np.ndarray, prompt: str = "") -> list[Word]:
        r = self.model.recognize(audio, sample_rate=SAMPLE_RATE)
        return _tokens_to_words(r.tokens or [], r.timestamps or [], len(audio) / SAMPLE_RATE)


def _tokens_to_words(tokens: list[str], stamps: list[float], duration: float) -> list[Word]:
    words: list[Word] = []
    last_tok: list[int] = []
    for i, tok in enumerate(tokens):
        if tok.startswith(" ") or not words:
            words.append(Word(stamps[i], stamps[i], tok))
            last_tok.append(i)
        else:
            words[-1].text += tok
            last_tok[-1] = i
    for w, i in zip(words, last_tok):
        w.end = stamps[i + 1] if i + 1 < len(stamps) else min(duration, stamps[i] + 0.3)
    return words


_HALLUCINATIONS = re.compile(
    r"субтитр|продолжение следует|спасибо за просмотр|редактор субтитров|"
    r"thank(s| you) for watching|subtitles by|amara\.org",
    re.IGNORECASE,
)


class WhisperASR:
    """Whisper large-v3-turbo via faster-whisper (CTranslate2, int8 on CPU). Higher latency than Parakeet."""

    name = "whisper"

    def __init__(self, model: str = "large-v3-turbo", language: str | None = None, threads: int = 0):
        from faster_whisper import WhisperModel

        self.language = language
        self.model = WhisperModel(
            model, device="cpu", compute_type="int8", cpu_threads=threads or (os.cpu_count() or 4)
        )
        self.transcribe(np.zeros(SAMPLE_RATE, np.float32))

    def transcribe(self, audio: np.ndarray, prompt: str = "") -> list[Word]:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            word_timestamps=True,
            initial_prompt=prompt or None,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        words: list[Word] = []
        for s in segments:
            if s.no_speech_prob > 0.6 or _HALLUCINATIONS.search(s.text):
                continue
            words.extend(Word(w.start, w.end, w.word) for w in s.words or [])
        return words


def load_asr(backend: str, language: str | None = None, providers: list[str] | None = None):
    if backend == "parakeet":
        return ParakeetASR(providers=providers)
    if backend == "whisper":
        return WhisperASR(language=language)
    raise ValueError(f"unknown backend: {backend}")
