"""V3：重疊區間扣除；V4：片段長度 1.5–15 秒、長段切開不丟棄。"""
import pytest

from ttsizer.core.segment import label_timeline, make_segments, overlap_regions, parse_rttm, split_long

A, B = "SPEAKER_00", "SPEAKER_01"


def inter(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def overlap_in_output(segs, turns):
    return sum(inter((s["start"], s["end"]), o) for s in segs for o in overlap_regions(turns))


@pytest.mark.parametrize(
    "name, turns",
    [
        ("head", [(0.0, 10.0, A), (0.0, 2.0, B)]),
        ("tail", [(0.0, 10.0, A), (8.0, 12.0, B)]),
        ("middle", [(0.0, 10.0, A), (4.0, 6.0, B)]),  # 重疊 2 秒：沒扣除時會留在輸出（不會被長度下限掩蓋）
        ("whole", [(0.0, 10.0, A), (0.0, 10.0, B)]),
    ],
)
def test_overlap_removed(name, turns):
    segs = make_segments([(0.0, 10.0)], turns, 1.5, 15.0)
    assert overlap_regions(turns), "測試資料必須真的有重疊"
    assert overlap_in_output(segs, turns) == pytest.approx(0.0, abs=1e-6)
    expected_sec = {"head": 8.0, "tail": 8.0, "middle": 8.0, "whole": 0.0}[name]
    assert sum(s["duration"] for s in segs) == pytest.approx(expected_sec, abs=0.01)


def test_overlap_middle_splits_into_two():
    segs = make_segments([(0.0, 10.0)], [(0.0, 10.0, A), (4.0, 6.0, B)], 1.5, 15.0)
    assert [(s["start"], s["end"]) for s in segs] == [(0.0, 4.0), (6.0, 10.0)]


def test_speaker_change_splits_and_gaps_merge():
    turns = [(0.0, 4.0, A), (4.5, 9.0, B)]
    segs = make_segments([(0.0, 9.0)], turns, 1.5, 15.0)
    # 4.0–4.5 沒有語者，併入前一段；換語者處切開
    assert [(s["start"], s["end"], s["speaker"]) for s in segs] == [(0.0, 4.5, A), (4.5, 9.0, B)]


def test_label_timeline():
    blocks = label_timeline([(0.0, 3.0, A), (2.0, 5.0, B)])
    assert blocks == [(0.0, 2.0, A), (2.0, 3.0, "<overlap>"), (3.0, 5.0, B)]


def test_parse_rttm():
    text = "SPEAKER v001 1 1.500 2.250 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
    assert parse_rttm(text) == [(1.5, 3.75, "SPEAKER_00")]


@pytest.mark.parametrize("length", [1.0, 1.49, 1.5, 7.3, 15.0, 15.01, 31.0, 100.0])
def test_duration_bounds(length):
    segs = make_segments([(10.0, 10.0 + length)], [(0.0, 200.0, A)], 1.5, 15.0)
    assert all(1.5 <= s["duration"] <= 15.0 for s in segs)
    if length >= 1.5:
        # 長段切開而不是丟棄：總長保留
        assert sum(s["duration"] for s in segs) == pytest.approx(length, abs=0.01)
    else:
        assert segs == []


def test_duration_without_rttm_speakers():
    segs = make_segments([(0.0, 40.0)], [], 1.5, 15.0)
    assert len(segs) == 3 and all(s["speaker"] is None for s in segs)


def test_split_long():
    assert split_long(0.0, 30.0, 15.0) == [(0.0, 15.0), (15.0, 30.0)]
    assert len(split_long(0.0, 30.1, 15.0)) == 3
