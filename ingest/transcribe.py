"""Step 2: speech-to-text with timestamps using OpenAI Whisper (runs locally)."""

from __future__ import annotations

from pathlib import Path


def load_whisper(model_name: str = "base"):
    try:
        import whisper  # openai-whisper, see requirements-ingest.txt
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise RuntimeError("openai-whisper is not installed: pip install -r requirements-ingest.txt") from e
    return whisper.load_model(model_name)


def transcribe(model, audio: Path, *, language: str | None = None, translate: bool = False) -> list[dict]:
    """Return Whisper segments as [{'start', 'end', 'text'}]."""
    result = model.transcribe(
        str(audio), language=language, task="translate" if translate else "transcribe", word_timestamps=False
    )
    return [
        {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"]}
        for s in result.get("segments", [])
        if s.get("text", "").strip()
    ]
