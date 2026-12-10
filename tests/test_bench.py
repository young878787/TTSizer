"""scripts/bench.py：R9 等價判定。"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bench_script", ROOT / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def rec(i, cat="neutral", tier="T2", sim=0.8, speech=0.9, text="あ"):
    return {"clip_id": f"v001_{i:06d}", "speaker": {"cos_sim": sim}, "audio_events": {"model": "CED-Base", "speech": speech},
            "emotion": {"scores": {"neutral": 0.5}}, "asr": {"text": text}, "classification": {"category": cat, "tier": tier}}


def write(out: Path, recs):
    (out / "metadata").mkdir(parents=True)
    (out / "metadata" / "master_metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_identical_is_equivalent(tmp_path):
    recs = [rec(i) for i in range(1000)]
    write(tmp_path / "a", recs)
    write(tmp_path / "b", recs)
    assert bench.equivalence(tmp_path / "a", tmp_path / "b") == {"cls_agree": 1.0, "score_max_diff": 0.0, "asr_same": 1.0, "ok": True}


def test_thresholds(tmp_path):
    base = [rec(i) for i in range(1000)]
    write(tmp_path / "base", base)
    # 5/1000 分類不同（99.5% 剛好合格）、分數差 0.02、20/1000 文字不同（98% 剛好合格）
    ok = [rec(i, cat="rejected" if i < 5 else "neutral", sim=0.82, text="い" if i < 20 else "あ") for i in range(1000)]
    write(tmp_path / "ok", ok)
    assert bench.equivalence(tmp_path / "base", tmp_path / "ok")["ok"] is True
    for name, kw in [("cls", {"cat": "rejected"}), ("diff", {"sim": 0.8201}), ("text", {"text": "い"})]:
        n = {"cls": 6, "diff": 1, "text": 21}[name]
        bad = [rec(i, **(kw if i < n else {})) for i in range(1000)]
        write(tmp_path / name, bad)
        assert bench.equivalence(tmp_path / "base", tmp_path / name)["ok"] is False, name


def test_clip_count_mismatch(tmp_path):
    write(tmp_path / "a", [rec(i) for i in range(10)])
    write(tmp_path / "b", [rec(i) for i in range(9)])
    assert bench.equivalence(tmp_path / "a", tmp_path / "b")["ok"] is False
