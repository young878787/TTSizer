"""S6 export_classify：匯出切片、合併總表、分類、清單、hardlink 分類資料夾、報告與抽聽清單。

純 CPU，不載入任何模型、不初始化 CUDA；調門檻或換基準聲紋後只需重跑這個階段。
① 從原始來源切片（downmix mono、PCM_16），範圍＝全部片段，已存在就跳過
② 合併 master_metadata.jsonl（cos_sim 每次用當前基準聲紋重算）
③ 依 config `classify` 的門檻分類（規則見 classify()，計畫 §1.5）
④ manifests/*.list（`audio_path|text`）
⑤ 清空後重建 categorized/（hardlink，同一磁碟、不需系統管理員權限）
⑥ reports/summary.json 與 reports/listening/<類別>.tsv（各類隨機抽 N 句）
"""
import json
import logging
import os
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from ttsizer.utils.cache import StageCache, atomic_output, atomic_write_text, read_jsonl, stage_key, write_jsonl
from ttsizer.utils.paths import Paths

logger = logging.getLogger("export_classify")

STAGE = "export"
UPSTREAM = "segment"
CATEGORIES = ["neutral/T1", "neutral/T2", "neutral/T3", "screaming", "singing", "rejected"]
MANIFESTS = {"neutral/T1": "neutral_T1", "neutral/T2": "neutral_T2", "neutral/T3": "neutral_T3",
             "screaming": "screaming", "singing": "singing"}

DEFAULT_RULES: Dict[str, Any] = {
    "rules_version": "r1",
    "spk_min": 0.50,
    "singing": {"ced_singing": 0.25, "ced_music": 0.35},
    "screaming": {"ced_screaming": 0.20, "ced_shout": 0.25, "clipping_ratio": 0.005,
                  "emo_labels": ["angry", "fearful", "surprised"], "emo_prob": 0.70, "emo_rms_over_baseline_db": 6.0},
    "neutral": {"ced_speech": 0.60, "spk_min": 0.65},
    "T1": {"spk_min": 0.75, "emo_neutral": 0.70, "ced_laughter": 0.10, "ced_singing": 0.05, "ced_screaming": 0.05,
           "clipping_ratio": 0.0, "cps_min": 2.5, "cps_max": 9.0, "max_repeat": 4},
    "T2": {"spk_min": 0.70, "emo_neutral_happy": 0.65, "ced_laughter": 0.25, "ced_singing": 0.10, "ced_screaming": 0.10,
           "clipping_ratio": 0.001, "cps_min": 2.0, "cps_max": 10.0},
    "garbled": {"cps_max": 20.0, "max_repeat": 10},
}


def merge_rules(user: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    rules = json.loads(json.dumps(DEFAULT_RULES))
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(rules.get(k), dict):
            rules[k].update(v)
        else:
            rules[k] = v
    return rules


def asr_problem(asr: Optional[Dict[str, Any]], g: Dict[str, Any]) -> Optional[str]:
    if not asr:
        return "asr_missing"
    if not asr["text"].strip() or asr["text_len"] == 0:
        return "asr_empty"
    if asr["cps"] > g["cps_max"] or asr["max_repeat"] >= g["max_repeat"]:
        return "asr_garbled"
    return None


def classify(rec: Dict[str, Any], rules: Dict[str, Any], rms_baseline_db: Optional[float]) -> Tuple[str, Optional[str], str]:
    """回傳（category, tier, reason）。優先順序：singing > screaming > neutral(T1>T2>T3) > rejected。"""
    sim = rec["speaker"]["cos_sim"]
    ev = rec["audio_events"]
    emo = rec["emotion"]["scores"]
    clip = rec["acoustic"]["clipping_ratio"]
    asr = rec.get("asr")
    if sim < rules["spk_min"]:
        return "rejected", None, "spk_low"

    s = rules["singing"]
    if ev["singing"] >= s["ced_singing"] or ev["music"] >= s["ced_music"]:
        return "singing", None, "singing"

    sc = rules["screaming"]
    top = rec["emotion"]["top_label"]
    loud = rms_baseline_db is not None and rec["acoustic"]["rms_db"] >= rms_baseline_db + sc["emo_rms_over_baseline_db"]
    if (ev["screaming"] >= sc["ced_screaming"] or ev["shout"] >= sc["ced_shout"] or clip >= sc["clipping_ratio"]
            or (top in sc["emo_labels"] and emo.get(top, 0.0) >= sc["emo_prob"] and loud)):
        return "screaming", None, "screaming"

    n = rules["neutral"]
    if ev["speech"] < n["ced_speech"]:
        return "rejected", None, "speech_low"
    if sim < n["spk_min"]:
        return "rejected", None, "spk_below_neutral"
    problem = asr_problem(asr, rules["garbled"])
    if problem:
        return "rejected", None, problem

    t1, t2 = rules["T1"], rules["T2"]
    if (sim >= t1["spk_min"] and emo.get("neutral", 0.0) >= t1["emo_neutral"] and ev["laughter"] < t1["ced_laughter"]
            and ev["singing"] < t1["ced_singing"] and ev["screaming"] < t1["ced_screaming"] and clip <= t1["clipping_ratio"]
            and t1["cps_min"] <= asr["cps"] <= t1["cps_max"] and asr["max_repeat"] < t1["max_repeat"]):
        return "neutral", "T1", "T1"
    if (sim >= t2["spk_min"] and emo.get("neutral", 0.0) + emo.get("happy", 0.0) >= t2["emo_neutral_happy"]
            and ev["laughter"] < t2["ced_laughter"] and ev["singing"] < t2["ced_singing"]
            and ev["screaming"] < t2["ced_screaming"] and clip < t2["clipping_ratio"]
            and t2["cps_min"] <= asr["cps"] <= t2["cps_max"]):
        return "neutral", "T2", "T2"
    return "neutral", "T3", "T3"


def export_clips(paths: Paths, vod: Dict[str, Any], segments: List[Dict[str, Any]], sample_rate: int) -> int:
    """回傳新寫出的檔案數；已存在的跳過。"""
    src = paths.input_dir / vod["source_file"]
    written = 0
    with sf.SoundFile(str(src)) as f:
        if f.samplerate != sample_rate:
            raise ValueError(f"{src.name} 取樣率 {f.samplerate} 與 export.sample_rate {sample_rate} 不同")
        for seg in segments:
            dst = paths.clip(vod["vod_id"], seg["clip_id"])
            if dst.exists():
                continue
            f.seek(round(seg["start"] * sample_rate))
            data = f.read(round(seg["end"] * sample_rate) - round(seg["start"] * sample_rate), dtype="float32", always_2d=True)
            with atomic_output(dst) as tmp:
                sf.write(str(tmp), data.mean(axis=1), sample_rate, subtype="PCM_16")
            written += 1
    return written


def build_records(paths: Paths, vod: Dict[str, Any], centroid: np.ndarray, centroid_version: str,
                  sample_rate: int) -> List[Dict[str, Any]]:
    vod_id = vod["vod_id"]
    segments = read_jsonl(paths.segments(vod_id))
    acoustic = read_jsonl(paths.scores("acoustic", vod_id))
    ced = read_jsonl(paths.scores("ced", vod_id))
    emo = read_jsonl(paths.scores("emo", vod_id))
    asr = {r["clip_id"]: r for r in read_jsonl(paths.scores("asr", vod_id))}
    emb = np.load(paths.scores("spk", vod_id)).astype(np.float32)
    c = centroid.astype(np.float32).reshape(-1)
    sims = (emb @ c) / np.maximum(np.linalg.norm(emb, axis=1) * np.linalg.norm(c), 1e-12)
    if not (len(segments) == len(acoustic) == len(ced) == len(emo) == len(emb)):
        raise RuntimeError(f"{vod_id} 片段數與分數筆數不一致，請重跑 score")
    records = []
    for i, seg in enumerate(segments):
        cid = seg["clip_id"]
        a = asr.get(cid)
        records.append({
            "clip_id": cid,
            "vod_id": vod_id,
            "source_file": vod["source_file"],
            "audio_path": paths.clip(vod_id, cid).relative_to(paths.root).as_posix()
            if paths.clip(vod_id, cid).is_relative_to(paths.root) else str(paths.clip(vod_id, cid)),
            "sample_rate": sample_rate,
            "start_sec": seg["start"],
            "end_sec": seg["end"],
            "duration": seg["duration"],
            "diar_speaker": seg["speaker"],
            "acoustic": {k: v for k, v in acoustic[i].items() if k != "clip_id"},
            "speaker": {"model": "CAM++", "embedding_ref": f"cache/scores/spk/{vod_id}.npy#{i}",
                        "centroid_version": centroid_version, "cos_sim": round(float(sims[i]), 4)},
            "audio_events": {"model": "CED-Base", **{k: v for k, v in ced[i].items() if k != "clip_id"}},
            "emotion": {"model": "emotion2vec_plus_large", "top_label": emo[i]["top_label"], "scores": emo[i]["scores"]},
            "asr": None if a is None else {"model": "neosophie/Qwen3-ASR-1.7B-JA", "text": a["text"], "language": a["language"],
                                           "cps": a["cps"], "text_len": a["text_len"], "en_ratio": a["en_ratio"],
                                           "max_repeat": a["max_repeat"]},
        })
    return records


def rebuild_categorized(paths: Paths, records: List[Dict[str, Any]]) -> None:
    root = paths.categorized_dir
    if root.exists():
        shutil.rmtree(root)
    for cat in CATEGORIES:
        (root / cat).mkdir(parents=True, exist_ok=True)
    for r in records:
        cat = category_dir(r)
        os.link(paths.root / r["audio_path"], root / cat / f"{r['clip_id']}.wav")


def category_dir(r: Dict[str, Any]) -> str:
    c = r["classification"]
    return f"neutral/{c['tier']}" if c["category"] == "neutral" else c["category"]


def write_reports(paths: Paths, records: List[Dict[str, Any]], listen_n: int, seed: int) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for r in records:
        by_cat[category_dir(r)].append(r)
    reasons: Dict[str, int] = {}
    for r in records:
        reasons[r["classification"]["reason"]] = reasons.get(r["classification"]["reason"], 0) + 1
    sims = np.array([r["speaker"]["cos_sim"] for r in records]) if records else np.zeros(0)
    with_asr = [r for r in records if r["asr"] is not None]
    summary = {
        "clips": len(records),
        "hours": round(sum(r["duration"] for r in records) / 3600, 3),
        "categories": {c: {"clips": len(v), "hours": round(sum(r["duration"] for r in v) / 3600, 3)} for c, v in by_cat.items()},
        "reasons": dict(sorted(reasons.items())),
        "spk_sim_percentiles": {str(p): round(float(np.percentile(sims, p)), 4) for p in (5, 25, 50, 75, 95)} if len(sims) else {},
        "spk_sim_below_0.50_ratio": round(float((sims < 0.50).mean()), 4) if len(sims) else None,
        "asr_clips": len(with_asr),
        "asr_empty_ratio": round(sum(1 for r in with_asr if not r["asr"]["text"].strip()) / len(with_asr), 4) if with_asr else None,
    }
    atomic_write_text(paths.reports_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
    rng = random.Random(seed)
    for cat, items in by_cat.items():
        pick = rng.sample(items, min(listen_n, len(items)))
        lines = ["clip_id\taudio_path\tduration\tspk_sim\tspeech\tsinging\tmusic\tscreaming\tshout\tlaughter\temo_top\temo_neutral\tclipping\tcps\treason\ttext"]
        for r in pick:
            ev, a = r["audio_events"], r["asr"] or {}
            lines.append("\t".join(str(x) for x in [
                r["clip_id"], r["audio_path"], r["duration"], r["speaker"]["cos_sim"], ev["speech"], ev["singing"], ev["music"],
                ev["screaming"], ev["shout"], ev["laughter"], r["emotion"]["top_label"], r["emotion"]["scores"].get("neutral"),
                r["acoustic"]["clipping_ratio"], a.get("cps", ""), r["classification"]["reason"],
                (a.get("text") or "").replace("\t", " ").replace("\n", " ")]))
        atomic_write_text(paths.reports_dir / "listening" / f"{cat.replace('/', '_')}.tsv", "\n".join(lines) + "\n")
    return summary


def run(cfg: Dict[str, Any], paths: Paths, vods: List[Dict[str, Any]]) -> float:
    export_cfg = cfg.get("export") or {}
    sample_rate = int(export_cfg.get("sample_rate", 44100))
    rules = merge_rules(cfg.get("classify"))
    if not paths.centroid.exists():
        raise FileNotFoundError(f"缺少基準聲紋 {paths.centroid}；請先用 scripts/build_centroid.py 建立")
    centroid = np.load(paths.centroid)
    meta_path = paths.centroid.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    cache = StageCache(paths)

    records: List[Dict[str, Any]] = []
    total = 0.0
    for vod in vods:
        vod_id = vod["vod_id"]
        upstream = cache.done_key(UPSTREAM, vod_id)
        if upstream is None or cache.done_key("score", vod_id) is None:
            raise RuntimeError(f"{vod_id} 尚未完成 segment／score")
        segments = read_jsonl(paths.segments(vod_id))
        key = stage_key(STAGE, {"sample_rate": sample_rate, "subtype": "PCM_16", "downmix": "mean"}, upstream)
        clip_dir = paths.output_dir / "clips" / vod_id
        if cache.done_key(STAGE, vod_id) not in (None, key) and clip_dir.exists():
            logger.warning(f"{vod_id} 片段索引或匯出參數已變，刪除舊切片重匯")
            shutil.rmtree(clip_dir)

        def work(vod=vod, segments=segments) -> Dict[str, Any]:
            return {"written": export_clips(paths, vod, segments, sample_rate), "clips": len(segments)}

        cache.run(STAGE, vod_id, key, [paths.clip(vod_id, s["clip_id"]) for s in segments], work)
        vod_records = build_records(paths, vod, centroid, meta.get("version", "unknown"), sample_rate)
        for r in vod_records:
            cat, tier, reason = classify(r, rules, meta.get("rms_db_median"))
            r["classification"] = {"category": cat, "tier": tier, "rules_version": rules["rules_version"], "reason": reason}
        records.extend(vod_records)
        total += sum(s["duration"] for s in segments)

    write_jsonl(paths.metadata_dir / "master_metadata.jsonl", records)
    for cat, name in MANIFESTS.items():
        lines = [f"{r['audio_path']}|{r['asr']['text'] if r['asr'] else ''}" for r in records if category_dir(r) == cat]
        atomic_write_text(paths.manifests_dir / f"{name}.list", "".join(line + "\n" for line in lines))
    rebuild_categorized(paths, records)
    summary = write_reports(paths, records, int(export_cfg.get("listen_samples", 20)), int(export_cfg.get("listen_seed", 0)))
    logger.info(f"分類結果：{summary['categories']}")
    return total
