"""S2 diarize：Pyannote 3.1 語者分離，輸出 RTTM（重疊區間由 S3 從 RTTM 推得並切除）。

- 以記憶體張量 {"waveform", "sample_rate"} 輸入，避開 torchaudio 讀檔相容問題。
- pipeline 設定用 scripts/download_models.py 產生的 AI_models/pyannote/config.yaml（權重皆為本機路徑）。
- 階段結束卸載模型並釋放 CUDA 快取。
"""
import gc
import logging
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

from ttsizer.utils.cache import StageCache, atomic_output, stage_key
from ttsizer.utils.paths import Paths

logger = logging.getLogger("diarize")

STAGE = "diarize"
UPSTREAM = "standardize"


def run(cfg: Dict[str, Any], paths: Paths, vods: List[Dict[str, Any]]) -> float:
    params = dict(cfg.get("diarize") or {})
    model_dir = paths.model("pyannote")
    cache = StageCache(paths)
    models = {"pyannote": cache.model_id(model_dir)}

    pending = []
    for vod in vods:
        vod_id = vod["vod_id"]
        upstream = cache.done_key(UPSTREAM, vod_id)
        if upstream is None:
            raise RuntimeError(f"{vod_id} 尚未完成 {UPSTREAM}")
        key = stage_key(STAGE, params, upstream, models)
        if cache.is_done(STAGE, vod_id, key, [paths.diar(vod_id)]):
            logger.info(f"{vod_id} 已有快取，略過")
        else:
            pending.append((vod_id, key))
    if not pending:
        return 0.0

    import torch  # 先 import torch，再載入其他 CUDA 套件
    from pyannote.audio import Pipeline
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from torch.torch_version import TorchVersion

    # torch >= 2.6 預設 weights_only=True；只把 pyannote 3.x checkpoint 用到的類別列入白名單
    with torch.serialization.safe_globals([TorchVersion, Problem, Resolution, Specifications]):
        pipeline = Pipeline.from_pretrained(str(model_dir / "config.yaml"))
    if pipeline is None:
        raise RuntimeError(f"無法載入 pyannote pipeline：{model_dir / 'config.yaml'}")
    pipeline.to(torch.device("cuda"))
    total = 0.0
    try:
        for vod_id, key in pending:
            audio, sr = sf.read(str(paths.audio16k(vod_id)), dtype="float32", always_2d=False)
            duration = len(audio) / sr

            def work(vod_id=vod_id, audio=audio, sr=sr) -> Dict[str, Any]:
                logger.info(f"{vod_id} 語者分離中（{len(audio) / sr / 3600:.2f} 小時）")
                waveform = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
                annotation = pipeline({"waveform": waveform, "sample_rate": sr})
                with atomic_output(paths.diar(vod_id)) as tmp:
                    with open(tmp, "w", encoding="utf-8") as f:
                        annotation.uri = vod_id
                        annotation.write_rttm(f)
                return {"speakers": sorted(annotation.labels()),
                        "overlap_sec": round(annotation.get_overlap().duration(), 3)}

            cache.run(STAGE, vod_id, key, [paths.diar(vod_id)], work)
            total += duration
    finally:
        pipeline = None
        gc.collect()
        torch.cuda.empty_cache()
    return total
