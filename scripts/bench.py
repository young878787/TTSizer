"""第二期參數調優（計畫 §1.8、R9）：一次只改一個變數，與基線比較，有效的改動疊加進新基線再測下一項。

用法（repo 根目錄，先完成基線：cache/、output/ 有兩場測試場次的完整結果）：
  uv run python scripts/bench.py [--groups asr_batch,score_batch,...] [--repeat 1]
  uv run python scripts/bench.py --confirm '{"asr_batch_size": 16}' --repeat 3   # 對選定設定連跑 3 次

做法：
- 每個候選在 cache_bench/<名稱>/、output_bench/<名稱>/ 執行；先以 hardlink 複製基線的 cache/（寫入一律原子改名，
  不會改到基線檔案），再刪掉受測階段的完成標記（ASR 刪掉轉錄快取），強制重跑。
- 等價判定（R9）：分類一致 ≥ 99.5%、CED／情緒／cos_sim 最大差 ≤ 0.02、ASR 文字完全相同 ≥ 98%。
- 選法：VRAM 峰值 < 15 GB、等價、受測階段牆鐘時間最短；都不如基線就保留基線值。
- 結果：output/reports/bench/summary.md 與 summary.json。
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
TMP_CONFIG = ROOT / "configs" / "_bench_tmp.yaml"
VRAM_LIMIT_MB = 15 * 1024
RUN_TIMEOUT_SEC = 6 * 3600

# §1.8 表格順序；stages＝受測階段（計時），rerun＝需要強制重跑的階段
GROUPS: List[Dict[str, Any]] = [
    {"name": "asr_batch", "key": "asr_batch_size", "values": [4, 8, 16, 32], "stages": ["asr"]},
    {"name": "asr_bucketing", "key": "asr_length_bucketing", "values": [False, True], "stages": ["asr"]},
    {"name": "score_batch", "key": "score_batch_size", "values": [8, 16, 32, 64], "stages": ["score"]},
    {"name": "num_workers", "key": "num_workers", "values": [2, 4, 6], "stages": ["score"]},
    {"name": "prefetch", "key": "prefetch_factor", "values": [2, 4], "stages": ["score"]},
    {"name": "ffmpeg_workers", "key": "standardize_workers", "values": [4, 6, 8], "stages": ["standardize"]},
    {"name": "ort_provider", "key": "ort_provider", "values": ["cuda", "cpu"], "stages": ["score"]},
]
DOWNSTREAM = {"standardize": [], "score": ["asr"], "asr": []}  # score 改了 embedding 可能讓新片段進入 ASR 範圍


def load_cfg() -> Dict[str, Any]:
    return yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def link_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    for p in src.rglob("*"):
        target = dst / p.relative_to(src)
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, target)


def prepare(name: str, base_cfg: Dict[str, Any], stages: List[str], vods: List[str]) -> Dict[str, Any]:
    cache = ROOT / "cache_bench" / name
    out = ROOT / "output_bench" / name
    link_tree(ROOT / "cache", cache)
    if out.exists():
        shutil.rmtree(out)
    (out / "metadata").mkdir(parents=True)
    for f in ("target_speaker_centroid.npy", "target_speaker_centroid.json"):
        os.link(ROOT / "output" / "metadata" / f, out / "metadata" / f)
    link_tree(ROOT / "output" / "clips", out / "clips")
    for stage in stages:
        shutil.rmtree(cache / "_state" / stage, ignore_errors=True)
        if stage == "asr":
            shutil.rmtree(cache / "scores" / "asr", ignore_errors=True)
    cfg = copy.deepcopy(base_cfg)
    cfg["paths"]["cache_dir"] = cache.relative_to(ROOT).as_posix()
    cfg["paths"]["output_dir"] = out.relative_to(ROOT).as_posix()
    cfg["pipeline_control"]["vod_ids"] = vods  # 只跑基準集，避免誤跑全量
    return cfg


def run_pipeline(cfg: Dict[str, Any], stages: List[str]) -> int:
    rerun = list(dict.fromkeys(stages + [d for s in stages for d in DOWNSTREAM.get(s, [])]))
    order = ["standardize", "score", "asr", "export_classify"]
    cfg["pipeline_control"]["run_only_stage"] = None
    first = min(order.index(s) for s in rerun)
    cfg["pipeline_control"]["start_stage"] = order[first]
    cfg["pipeline_control"]["end_stage"] = "export_classify"
    TMP_CONFIG.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        return subprocess.run([sys.executable, "-m", "ttsizer.main", "--config", str(TMP_CONFIG)], cwd=ROOT,
                              timeout=RUN_TIMEOUT_SEC).returncode
    finally:
        TMP_CONFIG.unlink(missing_ok=True)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bench_records(out: Path) -> List[Dict[str, Any]]:
    return [r for f in sorted((out / "reports" / "bench").glob("*.jsonl")) for r in read_jsonl(f)]


def equivalence(base_out: Path, cand_out: Path) -> Dict[str, Any]:
    base = {r["clip_id"]: r for r in read_jsonl(base_out / "metadata" / "master_metadata.jsonl")}
    cand = {r["clip_id"]: r for r in read_jsonl(cand_out / "metadata" / "master_metadata.jsonl")}
    common = sorted(set(base) & set(cand))
    if not common or len(common) != len(base):
        return {"ok": False, "reason": f"片段數不同：基線 {len(base)}、候選 {len(cand)}"}
    same_cls = sum(base[c]["classification"]["category"] == cand[c]["classification"]["category"]
                   and base[c]["classification"]["tier"] == cand[c]["classification"]["tier"] for c in common)
    max_diff = 0.0
    for c in common:
        b, k = base[c], cand[c]
        diffs = [abs(b["speaker"]["cos_sim"] - k["speaker"]["cos_sim"])]
        diffs += [abs(b["audio_events"][x] - k["audio_events"][x]) for x in b["audio_events"] if x != "model"]
        diffs += [abs(b["emotion"]["scores"][x] - k["emotion"]["scores"][x]) for x in b["emotion"]["scores"]]
        max_diff = max(max_diff, *diffs)
    both_asr = [c for c in common if base[c]["asr"] and cand[c]["asr"]]
    same_text = sum(base[c]["asr"]["text"] == cand[c]["asr"]["text"] for c in both_asr)
    res = {
        "cls_agree": round(same_cls / len(common), 5),
        "score_max_diff": round(max_diff, 5),
        "asr_same": round(same_text / len(both_asr), 5) if both_asr else 1.0,
    }
    res["ok"] = res["cls_agree"] >= 0.995 and res["score_max_diff"] <= 0.02 and res["asr_same"] >= 0.98
    return res


def measure(name: str, base_cfg: Dict[str, Any], perf: Dict[str, Any], stages: List[str], vods: List[str]) -> Dict[str, Any]:
    cfg = prepare(name, base_cfg, stages, vods)
    cfg["performance"] = perf
    t0 = time.perf_counter()
    rc = run_pipeline(cfg, stages)
    out = ROOT / cfg["paths"]["output_dir"]
    recs = [r for r in bench_records(out) if r["stage"] in stages]
    result: Dict[str, Any] = {"name": name, "performance": perf, "stages": stages, "returncode": rc,
                              "total_wall_sec": round(time.perf_counter() - t0, 1)}
    if rc != 0 or not recs:
        result.update({"ok": False, "reason": f"執行失敗（returncode={rc}）"})
        return result
    result["stage_wall_sec"] = round(sum(r["wall_sec"] for r in recs), 2)
    result["speed_x"] = [r["speed_x"] for r in recs]
    result["gpu_util_avg"] = [r["gpu_util_avg"] for r in recs]
    peaks = [r["vram_peak_smi_mb"] for r in recs if r["vram_peak_smi_mb"] is not None]
    result["vram_peak_smi_mb"] = max(peaks) if peaks else None
    result["vram_peak_torch_mb"] = max((r["vram_peak_torch_mb"] or 0) for r in recs)
    result["equivalence"] = equivalence(ROOT / "output", out)
    result["ok"] = result["equivalence"]["ok"] and (result["vram_peak_smi_mb"] or 0) < VRAM_LIMIT_MB
    return result


def write_summary(results: List[Dict[str, Any]], final_perf: Dict[str, Any]) -> None:
    out = ROOT / "output" / "reports" / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"results": results, "best_performance": final_perf},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 參數調優比較表", "", "| 組別 | 候選 | 受測階段 | 階段牆鐘(s) | 速度(x) | VRAM 峰值 smi(MB) | GPU% | 分類一致 | 分數最大差 | ASR 相同 | 合格 | 選用 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        eq = r.get("equivalence", {})
        lines.append(f"| {r.get('group', '')} | {r['name']} | {','.join(r['stages'])} | {r.get('stage_wall_sec', '')} | "
                     f"{r.get('speed_x', '')} | {r.get('vram_peak_smi_mb', '')} | {r.get('gpu_util_avg', '')} | "
                     f"{eq.get('cls_agree', '')} | {eq.get('score_max_diff', '')} | {eq.get('asr_same', '')} | "
                     f"{'✅' if r.get('ok') else '❌ ' + str(r.get('reason', eq.get('reason', '')))} | {'★' if r.get('chosen') else ''} |")
    lines += ["", "最佳設定：", "", "```json", json.dumps(final_perf, ensure_ascii=False, indent=1), "```", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", default="", help=f"逗號分隔，可選：{','.join(g['name'] for g in GROUPS)}")
    parser.add_argument("--repeat", type=int, default=1, help="每個候選重複次數（取最慢一次，任一次失敗即不合格）")
    parser.add_argument("--vods", default="v008,v014", help="基準集 vod_id（逗號分隔）")
    parser.add_argument("--confirm", default="", help="JSON：對這組 performance 覆寫連跑 --repeat 次（R9 ②）")
    args = parser.parse_args()
    base_cfg = load_cfg()
    vods = [v for v in args.vods.split(",") if v]
    perf = dict(base_cfg["performance"])
    results: List[Dict[str, Any]] = []

    if args.confirm:
        perf.update(json.loads(args.confirm))
        for i in range(args.repeat):
            r = measure(f"confirm{i + 1}", base_cfg, perf, ["standardize", "score", "asr"], vods)
            r["group"] = "confirm"
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
        write_summary(results, perf)
        return 0 if all(r["ok"] for r in results) else 1

    names = [n for n in args.groups.split(",") if n]
    for group in [g for g in GROUPS if not names or g["name"] in names]:
        best: Optional[Dict[str, Any]] = None
        for value in group["values"]:
            cand = {**perf, group["key"]: value}
            runs = [measure(f"{group['name']}-{value}", base_cfg, cand, group["stages"], vods) for _ in range(args.repeat)]
            r = max(runs, key=lambda x: x.get("stage_wall_sec") or float("inf"))
            r["ok"] = all(x["ok"] for x in runs)
            r["group"] = group["name"]
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
            if r["ok"] and (best is None or r["stage_wall_sec"] < best["stage_wall_sec"]):
                best = r
        if best is not None:
            best["chosen"] = True
            perf[group["key"]] = best["performance"][group["key"]]
        write_summary(results, perf)
    print(f"最佳設定：{json.dumps(perf, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
