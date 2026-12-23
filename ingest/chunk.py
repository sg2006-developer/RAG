"""Step 3: turn Whisper segments into retrievable chunks."""

from __future__ import annotations


def merge_segments(segments: list[dict], window_seconds: float = 0.0, max_chars: int = 600) -> list[dict]:
    """Merge consecutive segments into ~window_seconds chunks.

    window_seconds=0 keeps one chunk per Whisper segment (what the original
    index used). Larger windows give the LLM more context per hit at the cost
    of coarser timestamps.
    """
    if window_seconds <= 0:
        return [dict(s) for s in segments]
    chunks: list[dict] = []
    cur: dict | None = None
    for s in segments:
        fits = cur is not None and s["end"] - cur["start"] <= window_seconds
        if fits and len(cur["text"]) + len(s["text"]) <= max_chars:
            cur["end"] = s["end"]
            cur["text"] = f"{cur['text'].rstrip()} {s['text'].strip()}"
        else:
            if cur is not None:
                chunks.append(cur)
            cur = {"start": s["start"], "end": s["end"], "text": s["text"].strip()}
    if cur is not None:
        chunks.append(cur)
    return chunks
