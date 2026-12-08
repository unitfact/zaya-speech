"""Audio sources. Each delivers mono float32 chunks at 16 kHz to a callback."""

from __future__ import annotations

import sys
import threading
import time
import wave
from typing import Callable

import numpy as np
import soxr

from .asr import SAMPLE_RATE

Callback = Callable[[np.ndarray], None]


class _Resampler:
    def __init__(self, in_rate: float):
        self._rs = None if int(in_rate) == SAMPLE_RATE else soxr.ResampleStream(in_rate, SAMPLE_RATE, 1, dtype="float32")

    def __call__(self, mono: np.ndarray) -> np.ndarray:
        mono = np.ascontiguousarray(mono, dtype=np.float32)
        return mono if self._rs is None else self._rs.resample_chunk(mono)


class WasapiLoopbackSource:
    """Windows: captures everything played through the speakers / headphones (no virtual cable needed)."""

    def __init__(self, device: str | None = None):
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        self._pyaudio = pyaudio
        if device:
            infos = [d for d in self._pa.get_loopback_device_info_generator() if device.lower() in d["name"].lower()]
            if not infos:
                raise RuntimeError(f"loopback device not found: {device}")
            self.info = infos[0]
        else:
            self.info = self._pa.get_default_wasapi_loopback()
        self.name = self.info["name"]
        self._stream = None

    def start(self, cb: Callback) -> None:
        ch = int(self.info["maxInputChannels"])
        rate = int(self.info["defaultSampleRate"])
        resample = _Resampler(rate)

        def on_audio(data, frames, time_info, status):
            x = np.frombuffer(data, np.float32).reshape(-1, ch).mean(axis=1)
            cb(resample(x))
            return None, self._pyaudio.paContinue

        self._stream = self._pa.open(
            format=self._pyaudio.paFloat32,
            channels=ch,
            rate=rate,
            input=True,
            input_device_index=self.info["index"],
            frames_per_buffer=rate // 20,
            stream_callback=on_audio,
        )
        self._stream.start_stream()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        self._pa.terminate()


class SoundDeviceSource:
    """Microphone or a virtual loopback device (macOS: BlackHole, Linux: PulseAudio/PipeWire monitor)."""

    def __init__(self, device: str | None = None):
        import sounddevice as sd

        self._sd = sd
        self.device = device
        info = sd.query_devices(device, "input")
        self.name = info["name"]
        self._rate = int(info["default_samplerate"])
        self._ch = min(2, int(info["max_input_channels"]))
        self._stream = None

    def start(self, cb: Callback) -> None:
        resample = _Resampler(self._rate)

        def on_audio(indata, frames, time_info, status):
            cb(resample(indata.mean(axis=1)))

        self._stream = self._sd.InputStream(
            device=self.device,
            channels=self._ch,
            samplerate=self._rate,
            dtype="float32",
            blocksize=self._rate // 20,
            callback=on_audio,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()


class WavFileSource:
    """Plays a WAV file into the pipeline in real time (for testing without a live stream)."""

    def __init__(self, path: str, speed: float = 1.0):
        self.name = path
        self.speed = speed
        with wave.open(path) as w:
            raw = w.readframes(w.getnframes())
            ch, rate, width = w.getnchannels(), w.getframerate(), w.getsampwidth()
        if width != 2:
            raise RuntimeError("only 16-bit PCM WAV is supported")
        x = np.frombuffer(raw, np.int16).astype(np.float32).reshape(-1, ch).mean(axis=1) / 32768
        self.audio = _Resampler(rate)(x)
        self.finished = threading.Event()
        self._stop = threading.Event()

    def start(self, cb: Callback) -> None:
        def run():
            step = SAMPLE_RATE // 20
            t0 = time.monotonic()
            for i in range(0, len(self.audio), step):
                if self._stop.is_set():
                    break
                cb(self.audio[i : i + step])
                delay = t0 + (i + step) / SAMPLE_RATE / self.speed - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            cb(np.zeros(SAMPLE_RATE * 2, np.float32))  # trailing silence finalizes the last phrase
            self.finished.set()

        threading.Thread(target=run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


def open_source(file: str | None = None, device: str | None = None, mic: bool = False):
    if file:
        return WavFileSource(file)
    if sys.platform == "win32" and not mic:
        return WasapiLoopbackSource(device)
    return SoundDeviceSource(device)


def list_devices() -> None:
    if sys.platform == "win32":
        import pyaudiowpatch as pyaudio

        with pyaudio.PyAudio() as pa:
            print("Loopback-устройства (звук системы):")
            for d in pa.get_loopback_device_info_generator():
                print(f"  {d['name']}")
    import sounddevice as sd

    print("Устройства ввода:")
    for d in sd.query_devices():
        if d["max_input_channels"] > 0:
            print(f"  {d['name']}")
