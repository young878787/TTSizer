"""S1：ffmpeg 轉 16 kHz mono PCM_16，重跑命中快取。"""
import shutil

import numpy as np
import pytest
import soundfile as sf
from ttsizer.core import standardize
from ttsizer.core.register import register

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="需要 ffmpeg")


def test_convert_and_cache(paths):
    t = np.arange(44100) / 44100
    tone = np.sin(2 * np.pi * 440 * t)
    sf.write(str(paths.input_dir / "x.wav"), np.stack([0.4 * tone, 0.2 * tone], axis=1), 44100, subtype="PCM_16")
    vods = register(paths)
    cfg = {"standardize": {"sample_rate": 16000}, "performance": {"standardize_workers": 2}}
    assert standardize.run(cfg, paths, vods) == pytest.approx(1.0, abs=0.01)
    info = sf.info(str(paths.audio16k("v001")))
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert standardize.run(cfg, paths, vods) == 0.0
    # 降混是兩聲道平均：0.5*0.4 + 0.5*0.2 = 0.3 振幅的正弦，RMS = 0.3/sqrt(2)
    mono, _ = sf.read(str(paths.audio16k("v001")))
    assert np.sqrt(np.mean(mono[1000:-1000] ** 2)) == pytest.approx(0.3 / np.sqrt(2), abs=0.005)


def test_downmix_filter():
    assert standardize.downmix_filter(1) == "anull"
    assert standardize.downmix_filter(2) == "pan=mono|c0=0.5*c0+0.5*c1"
