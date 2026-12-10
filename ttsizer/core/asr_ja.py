"""S5 asr：Qwen3-ASR-1.7B-JA 轉錄 `spk_sim >= spk_sim_min` 的片段（GPU 單獨佔用）。

- spk_sim＝片段 CAM++ embedding 與基準聲紋（output/metadata/target_speaker_centroid.npy）的 cosine。
- 以 clip_id 為單位快取：門檻放寬時只補跑新進入範圍的片段；快取鍵含上游 segment 鍵與模型識別，
  上游或模型改變時舊紀錄作廢重跑。不剔除英文混說，不強制語言。
- 文字指標：CPS、文字長度、英文比例、最長重複次數（偵測重複幻覺）。
"""
import gc
import logging
import re
import unicodedata
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

from ttsizer.utils.cache import StageCache, read_jsonl, stage_key, write_jsonl
from ttsizer.utils.paths import Paths

logger = logging.getLogger("asr")

STAGE = "asr"
UPSTREAM = "segment"
DEFAULTS = {"spk_sim_min": 0.50, "max_new_tokens": 256}


def content_chars(text: str) -> List[str]:
    """計算 CPS 用的字元：去掉空白與標點符號。"""
    return [c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P")]


def max_repeat(text: str, max_unit: int = 8) -> int:
    """任一長度 1..max_unit 的子字串連續重複的最大次數（例：「ははははは」→ 5）。"""
    chars = "".join(content_chars(text))
    best = 1 if chars else 0
    for unit in range(1, max_unit + 1):
        m = re.findall(r"((.{%d})\2+)" % unit, chars)
        for whole, part in m:
            best = max(best, len(whole) // len(part))
    return best


def text_metrics(text: str, duration: float) -> Dict[str, Any]:
    chars = content_chars(text)
    latin = sum(1 for c in chars if c.isascii() and c.isalpha())
    return {
        "text_len": len(chars),
        "cps": round(len(chars) / duration, 3) if duration > 0 else 0.0,
        "en_ratio": round(latin / len(chars), 4) if chars else 0.0,
        "max_repeat": max_repeat(text),
    }


def cosine_to_centroid(emb: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    e = emb.astype(np.float32)
    c = centroid.astype(np.float32).reshape(-1)
    denom = np.linalg.norm(e, axis=1) * np.linalg.norm(c)
    return (e @ c) / np.maximum(denom, 1e-12)


def select_clips(segments: List[Dict[str, Any]], sims: np.ndarray, threshold: float, done_ids: set) -> List[int]:
    """需要轉錄的片段索引：聲紋達門檻且尚未有有效快取。"""
    return [i for i, s in enumerate(segments) if sims[i] >= threshold and s["clip_id"] not in done_ids]


def batches(indices: List[int], segments: List[Dict[str, Any]], size: int, bucketing: bool) -> List[List[int]]:
    order = sorted(indices, key=lambda i: segments[i]["duration"]) if bucketing else list(indices)
    return [order[k : k + size] for k in range(0, len(order), size)]


def run(cfg: Dict[str, Any], paths: Paths, vods: List[Dict[str, Any]]) -> float:
    params = {**DEFAULTS, **(cfg.get("asr") or {})}
    perf = cfg.get("performance") or {}
    if not paths.centroid.exists():
        raise FileNotFoundError(f"缺少基準聲紋 {paths.centroid}；請先用 scripts/build_centroid.py 建立（計畫 S4a）")
    centroid = np.load(paths.centroid)
    cache = StageCache(paths)
    model_dir = paths.model("qwen3_asr_1.7b_ja")
    models = {"qwen3_asr": cache.model_id(model_dir)}
    key_params = {"max_new_tokens": params["max_new_tokens"]}  # 門檻不進快取鍵：放寬時重用既有轉錄

    plan = []
    for vod in vods:
        vod_id = vod["vod_id"]
        upstream = cache.done_key(UPSTREAM, vod_id)
        if upstream is None or cache.done_key("score", vod_id) is None:
            raise RuntimeError(f"{vod_id} 尚未完成 segment／score")
        key = stage_key(STAGE, key_params, upstream, models)
        segments = read_jsonl(paths.segments(vod_id))
        sims = cosine_to_centroid(np.load(paths.scores("spk", vod_id)), centroid)
        old = [r for r in read_jsonl(paths.scores("asr", vod_id)) if r.get("key") == key]
        todo = select_clips(segments, sims, params["spk_sim_min"], {r["clip_id"] for r in old})
        logger.info(f"{vod_id} 達門檻 {int((sims >= params['spk_sim_min']).sum())}/{len(segments)} 片段，需轉錄 {len(todo)}")
        plan.append((vod_id, key, segments, old, todo))
    if not any(p[4] for p in plan):
        return 0.0

    import torch
    from qwen_asr import Qwen3ASRModel

    batch_size = int(perf.get("asr_batch_size", 4))
    model = Qwen3ASRModel.from_pretrained(str(model_dir), dtype=torch.bfloat16, device_map="cuda:0",
                                          max_inference_batch_size=batch_size, max_new_tokens=params["max_new_tokens"])
    total = 0.0
    try:
        for vod_id, key, segments, old, todo in plan:
            if not todo:
                continue
            audio = sf.SoundFile(str(paths.audio16k(vod_id)))
            records = {r["clip_id"]: r for r in old}
            for idx in batches(todo, segments, batch_size, bool(perf.get("asr_length_bucketing", False))):
                waves = []
                for i in idx:
                    audio.seek(round(segments[i]["start"] * 16000))
                    waves.append((audio.read(round(segments[i]["duration"] * 16000), dtype="float32"), 16000))
                results = model.transcribe(audio=waves)
                for i, res in zip(idx, results):
                    seg = segments[i]
                    records[seg["clip_id"]] = {"clip_id": seg["clip_id"], "key": key, "text": res.text,
                                               "language": res.language, **text_metrics(res.text, seg["duration"])}
                    total += seg["duration"]
            audio.close()
            order = {s["clip_id"]: n for n, s in enumerate(segments)}
            write_jsonl(paths.scores("asr", vod_id), sorted(records.values(), key=lambda r: order.get(r["clip_id"], 1 << 30)))
            logger.info(f"{vod_id} 轉錄完成，共 {len(records)} 筆")
    finally:
        model = None
        gc.collect()
        torch.cuda.empty_cache()
    return total
