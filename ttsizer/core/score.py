"""S4 score：一個 DataLoader 依片段索引讀音訊，同一個 batch 同時餵 CAM++、CED、emotion2vec+；全部片段都跑。

- CPU worker：讀 16 kHz 片段、算 CAM++ 的 fbank、從原始來源檔算聲學指標（clipping_ratio 用原始取樣率）。
- GPU：CAM++、CED 用 ONNX Runtime（逐片段推論，避免 padding 改變結果）；emotion2vec+ 用 FunASR（fp16）。
- 產物：cache/scores/{acoustic,ced,emo}/<vod_id>.jsonl、cache/scores/spk/<vod_id>.npy（float16，列順序＝片段順序）、
  cache/scores/ced/<vod_id>.npy（AudioSet 527 類完整機率，float16）。
"""
import gc
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

from ttsizer.utils.cache import StageCache, atomic_output, read_jsonl, stage_key, write_jsonl
from ttsizer.utils.paths import Paths

logger = logging.getLogger("score")

STAGE = "score"
UPSTREAM = "segment"

# jsonl 裡保留的 AudioSet 類別（完整 527 類另存 npy）
CED_LABELS = {"speech": "Speech", "singing": "Singing", "music": "Music", "screaming": "Screaming",
              "shout": "Shout", "laughter": "Laughter", "sigh": "Sigh"}
CED_MAX_SAMPLES = 10 * 16000
EMO_LABELS = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]

DEFAULTS = {"clip_threshold": 0.999, "campplus_file": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"}


def acoustic_metrics(frames: np.ndarray, clip_threshold: float) -> Dict[str, float]:
    """frames：(N, C) float32，原始取樣率。"""
    if frames.size == 0:
        return {"rms_db": -120.0, "peak_db": -120.0, "clipping_ratio": 0.0}
    mono = frames.mean(axis=1)
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(frames)))
    clipped = float(np.mean(np.any(np.abs(frames) >= clip_threshold, axis=1)))
    return {"rms_db": round(20 * math.log10(max(rms, 1e-6)), 2), "peak_db": round(20 * math.log10(max(peak, 1e-6)), 2),
            "clipping_ratio": round(clipped, 6)}


def campplus_fbank(wave: np.ndarray):
    """3D-Speaker 的前處理：80 維 Kaldi fbank（dither 0）＋逐句減均值。"""
    import torch
    import torchaudio.compliance.kaldi as kaldi

    feat = kaldi.fbank(torch.from_numpy(wave).unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0.0)
    return (feat - feat.mean(dim=0, keepdim=True)).numpy()


class ClipDataset:
    """torch Dataset 介面（Windows spawn：放模組層級，可 pickle）。"""

    def __init__(self, segments: List[Dict[str, Any]], audio16k: str, source: str, clip_threshold: float):
        self.segments = segments
        self.audio16k = audio16k
        self.source = source
        self.clip_threshold = clip_threshold
        self.source_sr = sf.info(source).samplerate

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        seg = self.segments[i]
        wave, _ = sf.read(self.audio16k, start=round(seg["start"] * 16000), stop=round(seg["end"] * 16000), dtype="float32")
        src, _ = sf.read(self.source, start=round(seg["start"] * self.source_sr), stop=round(seg["end"] * self.source_sr),
                         dtype="float32", always_2d=True)
        return {"index": i, "wave": wave, "fbank": campplus_fbank(wave), **acoustic_metrics(src, self.clip_threshold)}


def collate(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return items


def ort_session(path: Path, provider: str):
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), providers=providers)
    logger.info(f"{path.name} providers：{sess.get_providers()}")
    return sess


class Scorers:
    """三個模型同時常駐。"""

    def __init__(self, paths: Paths, params: Dict[str, Any], perf: Dict[str, Any]):
        import torch  # noqa: F401  先 import torch，讓 ORT 共用同一份 CUDA／cuDNN DLL
        from funasr import AutoModel

        provider = perf.get("ort_provider", "cuda")
        self.spk = ort_session(paths.model("campplus") / params["campplus_file"], provider)
        self.ced = ort_session(paths.model("ced") / "model.onnx", provider)
        cfg = json.loads((paths.model("ced") / "config.json").read_text(encoding="utf-8"))
        label2id = {v: int(k) for k, v in cfg["id2label"].items()}
        self.ced_index = {k: label2id[v] for k, v in CED_LABELS.items()}
        self.emo = AutoModel(model=str(paths.model("emotion2vec_plus_large")), hub="hf", device="cuda:0",
                             disable_update=True, disable_pbar=True, log_level="ERROR")
        self.providers = {"campplus": self.spk.get_providers()[0], "ced": self.ced.get_providers()[0]}

    def embed(self, fbank: np.ndarray) -> np.ndarray:
        name = self.spk.get_inputs()[0].name
        return self.spk.run(None, {name: fbank[None].astype(np.float32)})[0][0]

    def events(self, wave: np.ndarray) -> np.ndarray:
        """CED 的 ONNX 位置編碼只涵蓋約 10 秒：較長的片段平均切成 ≤ 10 秒的塊，機率取平均。"""
        name = self.ced.get_inputs()[0].name
        n = max(1, math.ceil(len(wave) / CED_MAX_SAMPLES))
        chunks = np.array_split(wave.astype(np.float32), n)
        return np.mean([self.ced.run(None, {name: c[None]})[0][0] for c in chunks], axis=0)

    def emotions(self, waves: List[np.ndarray]) -> List[Dict[str, float]]:
        import torch

        with torch.autocast("cuda", dtype=torch.float16):
            res = self.emo.generate(waves, granularity="utterance", extract_embedding=False, batch_size=len(waves))
        out = []
        for r in res:
            scores = {EMO_LABELS[i] if i < len(EMO_LABELS) else str(i): 0.0 for i in range(len(EMO_LABELS))}
            for label, score in zip(r["labels"], r["scores"]):
                name = label.split("/")[-1]
                scores["unknown" if name == "<unk>" else name] = round(float(score), 5)
            out.append(scores)
        return out


def score_vod(scorers: Scorers, paths: Paths, vod: Dict[str, Any], params: Dict[str, Any], perf: Dict[str, Any]) -> Dict[str, Any]:
    from torch.utils.data import DataLoader

    vod_id = vod["vod_id"]
    segments = read_jsonl(paths.segments(vod_id))
    ds = ClipDataset(segments, str(paths.audio16k(vod_id)), str(paths.input_dir / vod["source_file"]), params["clip_threshold"])
    workers = int(perf.get("num_workers", 2))
    loader = DataLoader(ds, batch_size=int(perf.get("score_batch_size", 8)), num_workers=workers, collate_fn=collate,
                        prefetch_factor=int(perf.get("prefetch_factor", 2)) if workers > 0 else None)
    n = len(segments)
    emb = np.zeros((n, 192), dtype=np.float16)
    ced_full = None
    acoustic: List[Dict[str, Any]] = [{}] * n
    ced: List[Dict[str, Any]] = [{}] * n
    emo: List[Dict[str, Any]] = [{}] * n
    for batch in loader:
        emos = scorers.emotions([b["wave"] for b in batch])
        for b, e in zip(batch, emos):
            i = b["index"]
            clip_id = segments[i]["clip_id"]
            vec = scorers.embed(b["fbank"])
            emb[i] = vec.astype(np.float16)
            probs = scorers.events(b["wave"])
            if ced_full is None:
                ced_full = np.zeros((n, len(probs)), dtype=np.float16)
            ced_full[i] = probs.astype(np.float16)
            acoustic[i] = {"clip_id": clip_id, "rms_db": b["rms_db"], "peak_db": b["peak_db"], "clipping_ratio": b["clipping_ratio"]}
            ced[i] = {"clip_id": clip_id, **{k: round(float(probs[j]), 5) for k, j in scorers.ced_index.items()}}
            top = max((k for k in e if k != "unknown"), key=lambda k: e[k])
            emo[i] = {"clip_id": clip_id, "top_label": top, "scores": e}
    if ced_full is None:
        ced_full = np.zeros((0, 527), dtype=np.float16)

    write_jsonl(paths.scores("acoustic", vod_id), acoustic)
    write_jsonl(paths.scores("ced", vod_id), ced)
    write_jsonl(paths.scores("emo", vod_id), emo)
    with atomic_output(paths.scores("ced", vod_id).with_suffix(".npy")) as tmp:
        np.save(tmp, ced_full)
    with atomic_output(paths.scores("spk", vod_id)) as tmp:
        np.save(tmp, emb)
    return {"clips": n, "providers": scorers.providers}


def outputs(paths: Paths, vod_id: str) -> List[Path]:
    return [paths.scores("acoustic", vod_id), paths.scores("ced", vod_id), paths.scores("emo", vod_id),
            paths.scores("ced", vod_id).with_suffix(".npy"), paths.scores("spk", vod_id)]


def run(cfg: Dict[str, Any], paths: Paths, vods: List[Dict[str, Any]]) -> float:
    params = {**DEFAULTS, **(cfg.get("score") or {})}
    perf = cfg.get("performance") or {}
    cache = StageCache(paths)
    models = {
        "campplus": cache.model_id(paths.model("campplus") / params["campplus_file"]),
        "ced": cache.model_id(paths.model("ced")),
        "emotion2vec": cache.model_id(paths.model("emotion2vec_plus_large")),
    }
    # 執行後端不影響快取鍵（調優比較時要能重用同一份結果判斷等價），只記在 .done
    pending = []
    for vod in vods:
        upstream = cache.done_key(UPSTREAM, vod["vod_id"])
        if upstream is None:
            raise RuntimeError(f"{vod['vod_id']} 尚未完成 {UPSTREAM}")
        key = stage_key(STAGE, params, upstream, models)
        if cache.is_done(STAGE, vod["vod_id"], key, outputs(paths, vod["vod_id"])):
            logger.info(f"{vod['vod_id']} 已有快取，略過")
        else:
            pending.append((vod, key))
    if not pending:
        return 0.0

    import torch

    scorers = Scorers(paths, params, perf)
    total = 0.0
    try:
        for vod, key in pending:
            vod_id = vod["vod_id"]
            logger.info(f"{vod_id} 評分中")
            cache.run(STAGE, vod_id, key, outputs(paths, vod_id), lambda vod=vod: score_vod(scorers, paths, vod, params, perf))
            total += sf.info(str(paths.audio16k(vod_id))).duration
    finally:
        scorers = None
        gc.collect()
        torch.cuda.empty_cache()
    return total
