"""S1 standardize：用 ffmpeg 把來源轉成 16 kHz、mono、PCM_16 WAV，供全部分析模型共用。

- 不做響度正規化（會讓爆麥判斷失準）。
- 雙聲道以 0.5*L + 0.5*R 降為 mono（與 S6 匯出的降混方式一致）。
- 多個 ffmpeg 子程序並行，數量由 performance.standardize_workers 決定。
"""
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import soundfile as sf

from ttsizer.utils.cache import StageCache, atomic_output, stage_key
from ttsizer.utils.paths import Paths

logger = logging.getLogger("standardize")

STAGE = "standardize"


def downmix_filter(channels: int) -> str:
    if channels == 1:
        return "anull"
    terms = "+".join(f"{1.0 / channels:.6g}*c{i}" for i in range(channels))
    return f"pan=mono|c0={terms}"


def convert(src: Path, dst: Path, sample_rate: int, timeout: float) -> None:
    channels = sf.info(str(src)).channels
    with atomic_output(dst) as tmp:
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src), "-map", "0:a:0", "-af", downmix_filter(channels),
            "-ar", str(sample_rate), "-c:a", "pcm_s16le", "-map_metadata", "-1", str(tmp),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg 失敗（{result.returncode}）：{result.stderr.strip()[-500:]}")


def stage_params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {"sample_rate": int(cfg.get("standardize", {}).get("sample_rate", 16000)), "channels": 1, "codec": "pcm_s16le",
            "downmix": "mean"}


def run(cfg: Dict[str, Any], paths: Paths, vods: List[Dict[str, Any]]) -> float:
    """回傳本次實際轉檔的音訊秒數。"""
    params = stage_params(cfg)
    perf = cfg.get("performance", {})
    workers = int(perf.get("standardize_workers", 4))
    timeout = float(perf.get("ffmpeg_timeout_sec", 1800))
    cache = StageCache(paths)

    def one(vod: Dict[str, Any]) -> float:
        vod_id = vod["vod_id"]
        dst = paths.audio16k(vod_id)
        key = stage_key(STAGE, params, vod["fingerprint"])

        def work() -> Dict[str, Any]:
            logger.info(f"{vod_id} 轉 16 kHz mono：{vod['source_file']}")
            convert(paths.input_dir / vod["source_file"], dst, params["sample_rate"], timeout)
            return {"duration_sec": sf.info(str(dst)).duration}

        if cache.run(STAGE, vod_id, key, [dst], work):
            return sf.info(str(dst)).duration
        logger.info(f"{vod_id} 已有快取，略過")
        return 0.0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(one, vods))
