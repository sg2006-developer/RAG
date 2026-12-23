"""Step 1: extract a 16 kHz mono WAV track from each video with ffmpeg."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
_NAME_RE = re.compile(r"^\s*(\d+)\s*[_\-. ]+\s*(.+)$")


def parse_video_name(path: Path, fallback_number: int) -> tuple[str, str]:
    """'12_Semantic Tags.mp4' -> ('12', 'Semantic Tags'). Falls back to sort order."""
    m = _NAME_RE.match(path.stem)
    if m:
        return m.group(1), m.group(2).replace("_", " ").strip()
    return str(fallback_number), path.stem.replace("_", " ").strip()


def list_videos(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_EXTS)


def extract_audio(video: Path, out_dir: Path, *, overwrite: bool = False, runner=subprocess.run) -> Path:
    if shutil.which("ffmpeg") is None and runner is subprocess.run:
        raise RuntimeError("ffmpeg not found on PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{video.stem}.wav"
    if out.exists() and not overwrite:
        return out
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(out)]
    runner(cmd, check=True)
    return out
