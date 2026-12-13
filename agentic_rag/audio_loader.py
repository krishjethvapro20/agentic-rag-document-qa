"""Audio ingestion: speech to text with faster-whisper, grouped into time windows (no cloud, no API key).

Each window of about 45 seconds becomes one "page" of the document. The page number is the window's
start second plus one, so no extra metadata has to travel through the chunker, the stores or the
citation checker. When the answer is shown, `format_audio_citations` turns [talk.wav, p.754] back
into [talk.wav, 12:33].
"""
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".flac", ".ogg")
WINDOW_SECONDS = 45

_model = None
_model_lock = threading.Lock()


def mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def page_for_start(start_seconds: float) -> int:
    return int(start_seconds) + 1


def start_for_page(page: int) -> int:
    return max(0, int(page) - 1)


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:
                    raise RuntimeError("Audio files need faster-whisper: pip install faster-whisper") from exc
                _model = WhisperModel(
                    os.getenv("WHISPER_MODEL", "small"),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=int(os.getenv("WHISPER_THREADS", "8")),
                )
    return _model


def transcribe(path: str) -> List[Dict[str, Any]]:
    """Returns [{"start": s, "end": s, "text": str}, ...] for the speech in the file."""
    model = _get_model()
    segments, _info = model.transcribe(
        str(path), beam_size=5, vad_filter=True, language=(os.getenv("WHISPER_LANGUAGE") or None)
    )
    return [
        {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
        for s in segments
        if s.text and s.text.strip()
    ]


def segments_to_windows(segments: List[Dict[str, Any]], window_seconds: int = WINDOW_SECONDS) -> List[Tuple[int, str]]:
    windows: List[Tuple[int, str]] = []
    current: List[str] = []
    window_start = 0.0
    for seg in segments:
        if current and seg["start"] - window_start >= window_seconds:
            windows.append((page_for_start(window_start), " ".join(current)))
            current = []
        if not current:
            window_start = seg["start"]
        current.append(seg["text"])
    if current:
        windows.append((page_for_start(window_start), " ".join(current)))
    return windows


def load_audio_file(path: str) -> List[Tuple[int, str]]:
    return segments_to_windows(transcribe(path))


_AUDIO_CITATION = re.compile(
    r"\[\s*([^,\[\]]+?\.(?:mp3|wav|m4a|flac|ogg))\s*,\s*(?:v\d+\s*,\s*)?p\.?\s*(\d+)\s*\]",
    re.IGNORECASE,
)


def format_audio_citations(text: str) -> str:
    """[talk.wav, p.754] -> [talk.wav, 12:33]. Citations of other file types are left alone."""
    return _AUDIO_CITATION.sub(lambda m: f"[{m.group(1).strip()}, {mmss(start_for_page(int(m.group(2))))}]", text or "")
