"""Build embeddings.joblib from a folder of course videos.

    python -m ingest.build_index --videos ./videos --out embeddings.joblib

Requires ffmpeg on PATH, `pip install -r requirements-ingest.txt` and a running
Ollama with the embedding model pulled (`ollama pull bge-m3`).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from rag_service.config import Settings
from rag_service.llm import OllamaClient

from .audio import extract_audio, list_videos, parse_video_name
from .chunk import merge_segments
from .transcribe import load_whisper, transcribe

log = logging.getLogger("ingest")


def embed_in_batches(client: OllamaClient, texts: list[str], batch_size: int = 32) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        out.extend(client.embed(texts[i : i + batch_size]))
    return out


def build_frame(records: list[dict], embeddings: list[list[float]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df["embedding"] = embeddings
    return df[["number", "title", "start", "end", "text", "chunk_id", "embedding"]]


def run(
    videos_dir: Path,
    out: Path,
    work_dir: Path,
    *,
    whisper_model: str,
    language: str | None,
    translate: bool,
    window: float,
    client: OllamaClient,
) -> pd.DataFrame:
    model = load_whisper(whisper_model)
    records: list[dict] = []
    for i, video in enumerate(list_videos(videos_dir), start=1):
        number, title = parse_video_name(video, i)
        cache = work_dir / f"{video.stem}.json"
        if cache.exists():
            segments = json.loads(cache.read_text())
        else:
            audio = extract_audio(video, work_dir)
            segments = transcribe(model, audio, language=language, translate=translate)
            cache.write_text(json.dumps(segments))
        chunks = merge_segments(segments, window)
        log.info("video %s %r: %d segments -> %d chunks", number, title, len(segments), len(chunks))
        for j, c in enumerate(chunks):
            records.append({"number": number, "title": title, "chunk_id": j, **c})
    if not records:
        raise SystemExit(f"no transcribable videos found in {videos_dir}")
    df = build_frame(records, embed_in_batches(client, [r["text"] for r in records]))
    joblib.dump(df, out)
    log.info("wrote %d chunks to %s", len(df), out)
    return df


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("embeddings.joblib"))
    p.add_argument("--work-dir", type=Path, default=Path(".ingest_cache"))
    p.add_argument("--whisper-model", default="base")
    p.add_argument("--language", default=None, help="e.g. 'hi'; default lets Whisper detect it")
    p.add_argument("--translate", action="store_true", help="translate speech to English")
    p.add_argument("--window", type=float, default=0.0, help="merge segments into N-second chunks")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = Settings()
    client = OllamaClient(s.ollama_base_url, s.embed_model, s.gen_model, s.embed_timeout, s.gen_timeout)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    run(
        args.videos,
        args.out,
        args.work_dir,
        whisper_model=args.whisper_model,
        language=args.language,
        translate=args.translate,
        window=args.window,
        client=client,
    )


if __name__ == "__main__":
    main()
