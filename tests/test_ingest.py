from pathlib import Path

import joblib

from ingest import build_index
from ingest.audio import extract_audio, list_videos, parse_video_name
from ingest.chunk import merge_segments
from ingest.transcribe import transcribe
from rag_service.store import EmbeddingStore


def test_parse_video_name():
    assert parse_video_name(Path("12_Semantic Tags.mp4"), 1) == ("12", "Semantic Tags")
    assert parse_video_name(Path("3 - Basic_Structure.webm"), 1) == ("3", "Basic Structure")
    assert parse_video_name(Path("intro.mp4"), 4) == ("4", "intro")


def test_extract_audio_builds_ffmpeg_command(tmp_path):
    calls = []
    out = extract_audio(Path("/v/1_Intro.mp4"), tmp_path, runner=lambda cmd, check: calls.append(cmd))
    assert out == tmp_path / "1_Intro.wav"
    cmd = calls[0]
    assert cmd[0] == "ffmpeg" and "-vn" in cmd and cmd[cmd.index("-ar") + 1] == "16000"


def test_transcribe_maps_whisper_segments():
    class FakeWhisper:
        def transcribe(self, path, **kw):
            assert kw["task"] == "translate"
            return {"segments": [{"start": 0, "end": 1.5, "text": " hello"}, {"start": 2, "end": 3, "text": "  "}]}

    assert transcribe(FakeWhisper(), Path("a.wav"), translate=True) == [{"start": 0.0, "end": 1.5, "text": " hello"}]


def test_merge_segments_window():
    segs = [{"start": i * 4.0, "end": i * 4.0 + 3, "text": f"s{i}"} for i in range(6)]
    assert len(merge_segments(segs, 0)) == 6
    merged = merge_segments(segs, 10)
    assert merged[0] == {"start": 0.0, "end": 7.0, "text": "s0 s1"}
    assert sum(len(m["text"].split()) for m in merged) == 6


def test_build_index_end_to_end(tmp_path, monkeypatch):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "1_Intro.mp4").write_bytes(b"")
    (videos / "2_CSS Basics.mp4").write_bytes(b"")
    (videos / "notes.txt").write_text("ignored")
    assert [p.name for p in list_videos(videos)] == ["1_Intro.mp4", "2_CSS Basics.mp4"]

    monkeypatch.setattr(build_index, "load_whisper", lambda name: object())
    monkeypatch.setattr(build_index, "extract_audio", lambda v, d: d / f"{v.stem}.wav")
    monkeypatch.setattr(
        build_index,
        "transcribe",
        lambda m, a, **kw: [
            {"start": 0.0, "end": 2.0, "text": f"{a.stem} one"},
            {"start": 2.0, "end": 4.0, "text": f"{a.stem} two"},
        ],
    )

    class FakeClient:
        def embed(self, texts):
            return [[float(len(t)), 1.0, 0.0] for t in texts]

    out = tmp_path / "emb.joblib"
    work = tmp_path / "work"
    work.mkdir()
    df = build_index.run(
        videos, out, work, whisper_model="base", language=None, translate=False, window=0, client=FakeClient()
    )
    assert len(df) == 4 and set(df["number"]) == {"1", "2"}
    assert (work / "1_Intro.json").exists()  # transcripts cached for re-runs
    store = EmbeddingStore(joblib.load(out))
    assert store.dim == 3 and store.num_videos == 2
