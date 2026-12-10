"""V1：vod_id 穩定（只追加不重排）、指紋隨內容改變。"""
import os

from conftest import write_wav

from ttsizer.core.register import active_vods, fingerprint, register


def ids(records):
    return {r["source_file"]: r["vod_id"] for r in records}


def test_ids_stable_when_new_file_added(paths):
    for i, name in enumerate(["b.wav", "c.wav", "d.wav"]):
        write_wav(paths.input_dir / name, seed=i)
    first = ids(register(paths))
    assert first == {"b.wav": "v001", "c.wav": "v002", "d.wav": "v003"}

    write_wav(paths.input_dir / "a.wav", seed=9)  # 排序在最前面，也不能重排既有 ID
    second = ids(register(paths))
    assert {k: second[k] for k in first} == first
    assert second["a.wav"] == "v004"
    assert ids(register(paths)) == second  # 重登記不變


def test_only_top_level_wav(paths):
    write_wav(paths.input_dir / "x.wav")
    (paths.input_dir / "note.txt").write_text("x", encoding="utf-8")
    (paths.input_dir / "benchmark").mkdir()
    write_wav(paths.input_dir / "benchmark" / "y.wav")
    assert list(ids(register(paths))) == ["x.wav"]


def test_fingerprint_changes_with_content_and_keeps_id(paths):
    p = write_wav(paths.input_dir / "x.wav", seed=1)
    rec1 = register(paths)[0]
    st = p.stat()
    write_wav(p, seed=2)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))  # mtime 相同，只有內容不同
    assert fingerprint(p)["fingerprint"] != rec1["fingerprint"]
    rec2 = register(paths)[0]
    assert rec2["vod_id"] == rec1["vod_id"]
    assert rec2["fingerprint"] != rec1["fingerprint"]


def test_rename_keeps_id(paths):
    write_wav(paths.input_dir / "old.wav")
    write_wav(paths.input_dir / "other.wav", seed=3)
    before = ids(register(paths))
    (paths.input_dir / "old.wav").rename(paths.input_dir / "new.wav")
    after = ids(register(paths))
    assert after["new.wav"] == before["old.wav"]
    assert "old.wav" not in after


def test_active_vods_filters_missing_and_selected(paths):
    write_wav(paths.input_dir / "a.wav")
    write_wav(paths.input_dir / "b.wav", seed=1)
    records = register(paths)
    (paths.input_dir / "b.wav").unlink()
    assert [r["vod_id"] for r in active_vods(paths, records, None)] == ["v001"]
    assert [r["vod_id"] for r in active_vods(paths, records, ["v001"])] == ["v001"]
