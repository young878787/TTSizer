"""S4：聲學指標與 CED 長片段切塊。"""
import numpy as np
import pytest

from ttsizer.core.score import CED_MAX_SAMPLES, Scorers, acoustic_metrics


def test_acoustic_metrics_clipping_any_channel():
    frames = np.zeros((1000, 2), dtype=np.float32)
    frames[:10, 1] = 1.0  # 只有右聲道爆音也算
    m = acoustic_metrics(frames, 0.999)
    assert m["clipping_ratio"] == pytest.approx(0.01)
    assert m["peak_db"] == pytest.approx(0.0)


def test_acoustic_metrics_rms_and_threshold():
    t = np.arange(44100) / 44100
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    m = acoustic_metrics(np.stack([tone, tone], axis=1), 0.999)
    assert m["clipping_ratio"] == 0.0
    assert m["rms_db"] == pytest.approx(20 * np.log10(0.5 / np.sqrt(2)), abs=0.05)
    assert acoustic_metrics(np.zeros((0, 2), dtype=np.float32), 0.999)["clipping_ratio"] == 0.0


class FakeCed:
    """記錄每次輸入長度；超過上限就像真模型一樣失敗。"""

    def __init__(self):
        self.lengths = []

    def get_inputs(self):
        return [type("I", (), {"name": "waveform"})()]

    def run(self, _, feed):
        n = feed["waveform"].shape[1]
        if n > CED_MAX_SAMPLES:
            raise RuntimeError("too long")
        self.lengths.append(n)
        return [np.full((1, 3), len(self.lengths), dtype=np.float32)]


@pytest.mark.parametrize("seconds, chunks", [(3.0, 1), (10.0, 1), (10.5, 2), (14.9, 2), (25.0, 3)])
def test_ced_chunks_long_clips(seconds, chunks):
    s = Scorers.__new__(Scorers)
    s.ced = FakeCed()
    probs = s.events(np.zeros(int(seconds * 16000), dtype=np.float32))
    assert len(s.ced.lengths) == chunks
    assert sum(s.ced.lengths) == int(seconds * 16000)
    assert probs == pytest.approx(np.full(3, (chunks + 1) / 2))  # 各塊平均
