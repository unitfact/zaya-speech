"""Background worker: audio queue -> StreamingTranscriber -> caption text."""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import numpy as np

from .asr import SAMPLE_RATE
from .streaming import StreamingTranscriber, Update, Vad


class Captions:
    """Rolling caption text: finalized part + pending tail. Cleared after a long silence."""

    def __init__(self, clear_after: float = 6.0, max_chars: int = 600):
        self.clear_after = clear_after
        self.max_chars = max_chars
        self.final = ""
        self.pending = ""
        self.last_change = time.monotonic()

    def apply(self, upd: Update) -> bool:
        if not upd.committed and not upd.pending and not self.pending:
            return False
        if self.expired():
            self.final = ""
        self.final = (self.final + "".join(w.text for w in upd.committed))[-self.max_chars :]
        self.pending = "".join(w.text for w in upd.pending)
        self.last_change = time.monotonic()
        return True

    def expired(self) -> bool:
        return time.monotonic() - self.last_change > self.clear_after

    def clear(self) -> None:
        self.final = self.pending = ""


class Engine(threading.Thread):
    def __init__(self, asr, on_update: Callable[[Update, float], None], min_step: float = 0.25):
        super().__init__(daemon=True)
        self.transcriber = StreamingTranscriber(asr, Vad())
        self.on_update = on_update
        self.min_step = min_step
        self.paused = False
        self.samples_in = 0  # total samples received, i.e. "stream time"
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._stop = threading.Event()

    def push(self, chunk: np.ndarray) -> None:
        if not self.paused:
            self.samples_in += len(chunk)
            self._q.put(chunk)

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        fresh = 0
        while not self._stop.is_set():
            try:
                chunks = [self._q.get(timeout=0.05)]
            except queue.Empty:
                continue
            while not self._q.empty():
                chunks.append(self._q.get_nowait())
            chunk = np.concatenate(chunks)
            self.transcriber.feed(chunk)
            fresh += len(chunk)
            if fresh < self.min_step * SAMPLE_RATE:
                continue
            fresh = 0
            upd = self.transcriber.process()
            if upd:
                self.on_update(upd, self.samples_in / SAMPLE_RATE)
