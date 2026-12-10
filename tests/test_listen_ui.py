"""scripts/listen_ui.py：抽樣、標記以最後一筆為準、統計、HTTP 端點。"""
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from ttsizer.utils.paths import Paths

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("listen_ui_script", ROOT / "scripts" / "listen_ui.py")
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


def rec(i, vod="v001", cat="neutral", tier="T1"):
    cid = f"{vod}_{i:06d}"
    return {"clip_id": cid, "vod_id": vod, "audio_path": f"output/clips/{vod}/{cid}.wav", "duration": 2.0,
            "acoustic": {"rms_db": -25.0, "clipping_ratio": 0.0}, "speaker": {"cos_sim": 0.8},
            "audio_events": {"speech": 0.9, "singing": 0.0, "music": 0.0, "screaming": 0.0, "shout": 0.0, "laughter": 0.0},
            "asr": {"text": "テスト", "cps": 5.0},
            "classification": {"category": cat, "tier": tier, "rules_version": "r2", "reason": tier or cat}}


RECS = [rec(i) for i in range(10)] + [rec(i, "v002", "screaming", None) for i in range(5)]


def test_sample_filters_and_is_deterministic():
    picked = ui.sample(RECS, {}, category="screaming", n=3, seed=1)
    assert len(picked) == 3 and all(r["classification"]["category"] == "screaming" for r in picked)
    assert picked == ui.sample(RECS, {}, category="screaming", n=3, seed=1)
    assert {r["vod_id"] for r in ui.sample(RECS, {}, vod="v001", n=100)} == {"v001"}
    assert len(ui.sample(RECS, {}, n=100)) == 15


def test_sample_unreviewed_only():
    reviews = {"v002_000000": {"verdict": "ok"}}
    picked = ui.sample(RECS, reviews, category="screaming", n=100, unreviewed_only=True)
    assert len(picked) == 4 and "v002_000000" not in {r["clip_id"] for r in picked}


def test_load_reviews_latest_wins_and_clear(tmp_path):
    p = tmp_path / "review.jsonl"
    lines = [{"clip_id": "a", "verdict": "ok"}, {"clip_id": "a", "verdict": "bad"},
             {"clip_id": "b", "verdict": "ok"}, {"clip_id": "b", "verdict": None}]
    p.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert {k: v["verdict"] for k, v in ui.load_reviews(p).items()} == {"a": "bad"}


def test_summarize_uses_current_category():
    stats = ui.summarize(RECS, {"v001_000000": {"verdict": "bad"}, "v002_000001": {"verdict": "ok"}})
    assert stats["neutral/T1"] == {"total": 10, "ok": 0, "bad": 1}
    assert stats["screaming"] == {"total": 5, "ok": 1, "bad": 0}
    assert stats["rejected"] == {"total": 0, "ok": 0, "bad": 0}


@pytest.fixture
def server(tmp_path):
    paths = Paths(root=tmp_path, input_dir=tmp_path / "in", models_dir=tmp_path / "m", cache_dir=tmp_path / "cache",
                  output_dir=tmp_path / "output")
    paths.metadata_dir.mkdir(parents=True)
    (paths.metadata_dir / "master_metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECS), encoding="utf-8")
    wav = tmp_path / RECS[0]["audio_path"]
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"RIFFfake")
    srv = ui.make_server(paths, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", paths
    srv.shutdown()
    srv.server_close()


def urlopen(req):
    """本機環境實測新連線約 3–10% 被重置（裸 http.server 也一樣），重試以免測試受網路干擾。"""
    for k in range(5):
        try:
            return urllib.request.urlopen(req, timeout=5)
        except ConnectionResetError:
            if k == 4:
                raise


def get(url):
    with urlopen(url) as r:
        return r.status, r.read()


def post(url, obj):
    req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_endpoints(server):
    base, paths = server
    assert b"<title>" in get(base + "/")[1]
    meta = json.loads(get(base + "/api/meta")[1])
    assert meta["vods"] == ["v001", "v002"] and meta["stats"]["screaming"]["total"] == 5
    clips = json.loads(get(base + "/api/clips?category=neutral/T1&n=3&seed=2")[1])
    assert len(clips) == 3 and clips[0]["text"] == "テスト"
    assert get(base + "/audio/v001_000000") == (200, b"RIFFfake")
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/audio/v001_000001")  # 總表有、切片檔不存在
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/audio/..%2F..%2Fsecret")  # 只認總表內的 clip_id
    assert e.value.code == 404


def test_http_review_roundtrip(server):
    base, paths = server
    assert post(base + "/api/review", {"clip_id": "v001_000000", "verdict": "bad", "note": "其實是尖叫"})[0] == 200
    assert post(base + "/api/review", {"clip_id": "v001_000000", "verdict": "maybe"})[0] == 400
    assert post(base + "/api/review", {"clip_id": "nope", "verdict": "ok"})[0] == 400
    lines = (paths.reports_dir / "listening" / "review.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[-1])
    # 連線重置重試時可能重送：只要求所有紀錄都是這一筆合法標記，非法請求不得寫入
    assert {(json.loads(x)["clip_id"], json.loads(x)["verdict"]) for x in lines} == {("v001_000000", "bad")}
    assert entry["note"] == "其實是尖叫" and entry["category"] == "neutral/T1"
    assert json.loads(get(base + "/api/meta")[1])["stats"]["neutral/T1"]["bad"] == 1
    clips = json.loads(get(base + "/api/clips?category=neutral/T1&n=100&unreviewed=1")[1])
    assert "v001_000000" not in {c["clip_id"] for c in clips}
    assert post(base + "/api/review", {"clip_id": "v001_000000", "verdict": None})[0] == 200
    assert json.loads(get(base + "/api/meta")[1])["stats"]["neutral/T1"]["bad"] == 0


@pytest.mark.parametrize("header, expected", [
    (None, None), ("bytes=0-", (0, 99)), ("bytes=10-19", (10, 19)), ("bytes=90-200", (90, 99)),
    ("bytes=-30", (70, 99)), ("bytes=100-", False), ("bytes=5-2", False), ("bytes=-", False), ("items=0-1", False),
])
def test_parse_range(header, expected):
    assert ui.parse_range(header, 100) == expected


def test_http_audio_range(server):
    base, _ = server
    req = urllib.request.Request(base + "/audio/v001_000000", headers={"Range": "bytes=2-5"})
    with urlopen(req) as r:
        assert r.status == 206 and r.read() == b"FFfa"
        assert r.headers["Content-Range"] == "bytes 2-5/8" and r.headers["Accept-Ranges"] == "bytes"
    req = urllib.request.Request(base + "/audio/v001_000000", headers={"Range": "bytes=50-"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urlopen(req)
    assert e.value.code == 416


def test_stale_reviews_ignored_after_rule_change(tmp_path):
    """標記時是 rejected、現在規則改成 neutral/T1：舊標記不算進目前類別。"""
    paths = Paths(root=tmp_path, input_dir=tmp_path, models_dir=tmp_path, cache_dir=tmp_path, output_dir=tmp_path / "output")
    paths.metadata_dir.mkdir(parents=True)
    (paths.metadata_dir / "master_metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECS), encoding="utf-8")
    review = paths.reports_dir / "listening" / "review.jsonl"
    review.parent.mkdir(parents=True)
    review.write_text(json.dumps({"clip_id": "v001_000000", "verdict": "bad", "category": "rejected"}) + "\n"
                      + json.dumps({"clip_id": "v001_000001", "verdict": "ok", "category": "neutral/T1"}) + "\n",
                      encoding="utf-8")
    state = ui.State(paths)
    assert set(state.reviews) == {"v001_000001"}
    assert ui.summarize(state.records, state.reviews)["neutral/T1"] == {"total": 10, "ok": 1, "bad": 0}
