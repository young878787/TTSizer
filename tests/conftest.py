from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ttsizer.utils.paths import Paths


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    root = tmp_path / "repo"
    for d in ("input", "AI_models", "cache", "output"):
        (root / d).mkdir(parents=True)
    cfg = {"paths": {"input_dir": "input", "models_dir": "AI_models", "cache_dir": "cache", "output_dir": "output"}}
    return Paths.from_config(cfg, root)


def write_wav(path: Path, seconds: float = 0.5, sr: int = 44100, channels: int = 2, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((int(seconds * sr), channels)) * 0.1).astype(np.float32)
    sf.write(str(path), data, sr, subtype="PCM_16")
    return path
