"""S5：文字指標、聲紋門檻選片、只補跑新進入範圍的片段、長度分桶。"""
import numpy as np
import pytest

from ttsizer.core.asr_ja import batches, cosine_to_centroid, max_repeat, select_clips, text_metrics


def test_text_metrics_basic():
    m = text_metrics("今日はApexやろうかな。", 2.0)
    assert m["text_len"] == 12  # 句號不算
    assert m["cps"] == pytest.approx(6.0)
    assert m["en_ratio"] == pytest.approx(4 / 12, abs=1e-4)


def test_text_metrics_empty():
    assert text_metrics("", 3.0) == {"text_len": 0, "cps": 0.0, "en_ratio": 0.0, "max_repeat": 0}


@pytest.mark.parametrize("text, expected", [("ははははは", 5), ("ありがとう", 1), ("すごいすごいすごい", 3), ("a", 1)])
def test_max_repeat(text, expected):
    assert max_repeat(text) == expected


def test_cosine_and_select():
    centroid = np.array([1.0, 0.0])
    emb = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float16)
    sims = cosine_to_centroid(emb, centroid)
    assert sims == pytest.approx([1.0, 0.7071, 0.0], abs=1e-3)
    segs = [{"clip_id": f"v001_{i:06d}", "duration": 2.0} for i in range(3)]
    assert select_clips(segs, sims, 0.50, set()) == [0, 1]
    # 門檻放寬時，已轉錄的不重跑
    assert select_clips(segs, sims, 0.0, {"v001_000000", "v001_000001"}) == [2]
    assert select_clips(segs, np.array([0.4999, 0.50, 0.9]), 0.50, set()) == [1, 2]


def test_batches_bucketing():
    segs = [{"duration": d} for d in [5.0, 1.0, 3.0]]
    assert batches([0, 1, 2], segs, 2, False) == [[0, 1], [2]]
    assert batches([0, 1, 2], segs, 2, True) == [[1, 2], [0]]
