"""Offline text-to-speech engine running in a non-blocking background thread."""

from __future__ import annotations

import itertools
import queue
import threading
from abc import ABC, abstractmethod
from typing import Mapping

from assistive_detector.models import Announcement


class SpeechBackend(ABC):
    """Interface for pluggable offline TTS backends (e.g., pyttsx3, Piper)."""

    @abstractmethod
    def speak(self, announcement: Announcement) -> None:
        """Queue an announcement for non-blocking speech output."""

    @abstractmethod
    def start(self) -> None:
        """Start background resources if needed."""

    @abstractmethod
    def stop(self) -> None:
        """Cleanly stop and flush background resources."""


class NullSpeechBackend(SpeechBackend):
    """No-op backend for headless benchmarks and unit tests."""

    def __init__(self, record: bool = False) -> None:
        self.record = record
        self.spoken: list[Announcement] = []

    def speak(self, announcement: Announcement) -> None:
        if self.record:
            self.spoken.append(announcement)

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None


class Pyttsx3SpeechBackend(SpeechBackend):
    """Thread-safe offline TTS backend powered by `pyttsx3` (Windows SAPI5 / espeak).

    `pyttsx3.init()` is created inside the dedicated worker thread so Windows COM
    stays properly initialized and video capture never stalls while speaking.
    """

    def __init__(
        self,
        rate_wpm: int = 185,
        volume: float = 1.0,
        voice_id: str | None = None,
        max_queue_size: int = 4,
        print_to_console: bool = True,
    ) -> None:
        self.rate_wpm = int(rate_wpm)
        self.volume = max(0.0, min(1.0, float(volume)))
        self.voice_id = voice_id
        self.max_queue_size = max(1, int(max_queue_size))
        self.print_to_console = bool(print_to_console)

        # PriorityQueue stores (-priority, seq, announcement_or_None)
        self._queue: queue.PriorityQueue[tuple[int, int, Announcement | None]] = queue.PriorityQueue()
        self._counter = itertools.count()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.muted = False
        self.init_error: Exception | None = None

    @classmethod
    def from_config(cls, speech_cfg: Mapping) -> "Pyttsx3SpeechBackend":
        return cls(
            rate_wpm=int(speech_cfg.get("rate_wpm", 185)),
            volume=float(speech_cfg.get("volume", 1.0)),
            voice_id=speech_cfg.get("voice_id"),
            max_queue_size=int(speech_cfg.get("max_queue_size", 4)),
            print_to_console=bool(speech_cfg.get("print_to_console", True)),
        )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, name="tts-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put((-999, next(self._counter), None))
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def speak(self, announcement: Announcement) -> None:
        if self.muted or self._stop_event.is_set():
            return
        if self.print_to_console:
            print(f"[TTS p={announcement.priority}] {announcement.text}")

        with self._lock:
            # Drop stale items if queue exceeds limit to avoid lagging behind reality
            if self._queue.qsize() >= self.max_queue_size:
                if announcement.interrupt:
                    self._drain_unlocked()
                else:
                    self._drop_lowest_priority_unlocked()
            elif announcement.interrupt:
                self._drain_unlocked()

            self._queue.put((-announcement.priority, next(self._counter), announcement))

    def _drain_unlocked(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _drop_lowest_priority_unlocked(self) -> None:
        items = []
        while not self._queue.empty():
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if items:
            # Highest numeric key (-priority) is lowest priority; drop one
            items.sort(key=lambda item: (item[0], item[1]))
            items.pop()
            for item in items:
                self._queue.put(item)

    def _worker(self) -> None:
        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate_wpm)
            engine.setProperty("volume", self.volume)
            if self.voice_id:
                engine.setProperty("voice", self.voice_id)
        except Exception as exc:  # pragma: no cover - hardware/audio environment dependent
            self.init_error = exc
            print(f"[TTS WARNING] Failed to initialize pyttsx3 offline engine: {exc}")

        while not self._stop_event.is_set():
            try:
                _, _, ann = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if ann is None or self._stop_event.is_set():
                break
            if self.muted or engine is None:
                continue
            try:
                engine.say(ann.text)
                engine.runAndWait()
            except Exception as exc:  # pragma: no cover - driver runtime error
                print(f"[TTS WARNING] Speech synthesis error: {exc}")

        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


def build_speech_backend(speech_cfg: Mapping, enabled: bool = True) -> SpeechBackend:
    """Create the configured offline speech backend."""
    if not enabled:
        return NullSpeechBackend(record=False)
    engine_name = str(speech_cfg.get("engine", "pyttsx3")).strip().lower()
    if engine_name == "pyttsx3":
        return Pyttsx3SpeechBackend.from_config(speech_cfg)
    if engine_name in {"null", "none"}:
        return NullSpeechBackend(record=False)
    raise ValueError(f"Unsupported speech engine: {engine_name!r}. Supported: 'pyttsx3', 'none'.")
