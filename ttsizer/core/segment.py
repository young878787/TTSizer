"""S3 segment：Silero-VAD 找語音段，切除重疊區間，切成 1.5–15 秒片段索引（不產生音檔）。

切分規則：
1. VAD 語音段（Silero ONNX、CPU；max_speech_duration_s＝max_sec，優先在停頓處切）。
2. 由 RTTM 把時間軸分成：重疊（同時 ≥ 2 位語者）、單一語者、無語者三種區塊。
3. 語音段遇到重疊區塊就切斷並丟掉重疊部分；遇到「換成另一位語者」也切開，
   讓每個片段只含一位 pyannote 語者；無語者區塊併入相鄰片段。
4. 超過 max_sec 的片段平均切開（不丟棄）；短於 min_sec 的丟棄。
"""
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from ttsizer.utils.cache import StageCache, stage_key, write_jsonl
from ttsizer.utils.paths import Paths

logger = logging.getLogger("segment")

STAGE = "segment"
UPSTREAM = "diarize"
OVERLAP = "<overlap>"

Turn = Tuple[float, float, str]
Interval = Tuple[float, float]

DEFAULTS = {
    "min_sec": 1.5,
    "max_sec": 15.0,
    "vad_threshold": 0.5,
    "min_silence_ms": 300,
    "speech_pad_ms": 30,
}


def parse_rttm(text: str) -> List[Turn]:
    turns = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            start, dur = float(parts[3]), float(parts[4])
            turns.append((start, start + dur, parts[7]))
    return sorted(turns)


def label_timeline(turns: List[Turn]) -> List[Tuple[float, float, Optional[str]]]:
    """把有語者的時間軸切成區塊：(start, end, 語者 | OVERLAP)；相鄰同標籤合併。沒列出的時間＝無語者。"""
    points = sorted({t for s, e, _ in turns for t in (s, e)})
    blocks: List[Tuple[float, float, Optional[str]]] = []
    for a, b in zip(points, points[1:]):
        active = {spk for s, e, spk in turns if s < b and e > a}
        if not active:
            continue
        label = OVERLAP if len(active) >= 2 else next(iter(active))
        if blocks and blocks[-1][2] == label and math.isclose(blocks[-1][1], a):
            blocks[-1] = (blocks[-1][0], b, label)
        else:
            blocks.append((a, b, label))
    return blocks


def overlap_regions(turns: List[Turn]) -> List[Interval]:
    return [(s, e) for s, e, label in label_timeline(turns) if label == OVERLAP]


def split_speech(speech: Interval, blocks: List[Tuple[float, float, Optional[str]]]) -> List[Tuple[float, float, Optional[str]]]:
    """單一語音段依區塊切開：去掉重疊、換語者處切斷，無語者部分併入相鄰片段。"""
    s0, e0 = speech
    pieces: List[Tuple[float, float, Optional[str]]] = []
    cursor = s0
    for bs, be, label in blocks:
        if be <= s0 or bs >= e0:
            continue
        bs, be = max(bs, s0), min(be, e0)
        if bs > cursor:
            pieces.append((cursor, bs, None))
        pieces.append((bs, be, label))
        cursor = be
    if cursor < e0:
        pieces.append((cursor, e0, None))

    out: List[Tuple[float, float, Optional[str]]] = []
    cur: Optional[List[Any]] = None
    for ps, pe, label in pieces:
        if label == OVERLAP:
            if cur:
                out.append(tuple(cur))
            cur = None
        elif cur is None:
            cur = [ps, pe, label]
        elif label is None or cur[2] is None or cur[2] == label:
            cur[1] = pe
            cur[2] = cur[2] or label
        else:
            out.append(tuple(cur))
            cur = [ps, pe, label]
    if cur:
        out.append(tuple(cur))
    return out


def split_long(start: float, end: float, max_sec: float) -> List[Interval]:
    n = max(1, math.ceil((end - start) / max_sec - 1e-9))
    step = (end - start) / n
    return [(start + i * step, end if i == n - 1 else start + (i + 1) * step) for i in range(n)]


def make_segments(speech: List[Interval], turns: List[Turn], min_sec: float, max_sec: float) -> List[Dict[str, Any]]:
    blocks = label_timeline(turns)
    segs = []
    for sp in speech:
        for s, e, spk in split_speech(sp, blocks):
            for a, b in split_long(s, e, max_sec - 0.002):  # 留 rounding 餘裕，切開的片段不會因四捨五入超過上限
                if b - a >= min_sec:
                    segs.append({"start": round(a, 3), "end": round(b, 3), "speaker": spk})
    for seg in segs:  # 四捨五入後再夾一次，確保長度落在範圍內
        seg["duration"] = round(seg["end"] - seg["start"], 3)
    return [s for s in segs if min_sec <= s["duration"] <= max_sec]


def vad_speech(audio_path, params: Dict[str, Any], model_path) -> List[Interval]:
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps
    from silero_vad.utils_vad import OnnxWrapper

    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    model = OnnxWrapper(str(model_path), force_onnx_cpu=True)
    stamps = get_speech_timestamps(
        torch.from_numpy(audio), model, sampling_rate=sr, threshold=params["vad_threshold"],
        min_silence_duration_ms=params["min_silence_ms"], speech_pad_ms=params["speech_pad_ms"],
        max_speech_duration_s=params["max_sec"], return_seconds=False,
    )
    return [(s["start"] / sr, s["end"] / sr) for s in stamps]


def run(cfg: Dict[str, Any], paths: Paths, vods: List[Dict[str, Any]]) -> float:
    params = {**DEFAULTS, **(cfg.get("segment") or {})}
    model_path = paths.model("silero_vad") / "silero_vad.onnx"
    cache = StageCache(paths)
    models = {"silero_vad": cache.model_id(model_path)}
    total = 0.0
    for vod in vods:
        vod_id = vod["vod_id"]
        upstream = cache.done_key(UPSTREAM, vod_id)
        if upstream is None:
            raise RuntimeError(f"{vod_id} 尚未完成 {UPSTREAM}")
        key = stage_key(STAGE, params, upstream, models)
        out = paths.segments(vod_id)

        def work(vod_id=vod_id, out=out) -> Dict[str, Any]:
            turns = parse_rttm(paths.diar(vod_id).read_text(encoding="utf-8"))
            speech = vad_speech(paths.audio16k(vod_id), params, model_path)
            segs = make_segments(speech, turns, params["min_sec"], params["max_sec"])
            records = [{"clip_id": f"{vod_id}_{i:06d}", "vod_id": vod_id, **s} for i, s in enumerate(segs)]
            write_jsonl(out, records)
            info = {
                "segments": len(records),
                "segment_sec": round(sum(r["duration"] for r in records), 3),
                "speech_sec": round(sum(e - s for s, e in speech), 3),
                "overlap_sec": round(sum(e - s for s, e in overlap_regions(turns)), 3),
            }
            logger.info(f"{vod_id} 片段：{info}")
            return info

        if cache.run(STAGE, vod_id, key, [out], work):
            import soundfile as sf
            total += sf.info(str(paths.audio16k(vod_id))).duration
        else:
            logger.info(f"{vod_id} 已有快取，略過")
    return total
