"""S4a 基準聲紋：從 S4 結果列出候選片段供試聽，依勾選結果平均 CAM++ embedding（計畫 §1.4 S4a）。

用法（repo 根目錄，不需 GPU）：
  uv run python scripts/build_centroid.py candidates [--vod v008 ...] [--n 60]
      → 匯出候選音檔到 output/reports/centroid/candidates/，並寫 output/reports/centroid/selection.tsv
  在 selection.tsv 的第一欄填 x 勾選 20–30 句（試聽 candidates/ 裡的同名檔）
  uv run python scripts/build_centroid.py build --version c1
      → output/metadata/target_speaker_centroid.npy（float32）＋ target_speaker_centroid.json（版本、句子、F0／RMS 基準）

候選條件：片段所屬 pyannote 語者為該場主要語者、無笑聲／音樂／唱歌、無爆音、長度 3–10 秒，依 CED speech 機率排序。
實測 emotion2vec+ 對本資料幾乎不給 neutral（v008：emo_neutral >= 0.7 為 0／375），因此不以情緒排序，只在清單列出供參考。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ttsizer.utils.cache import atomic_output, atomic_write_text, read_jsonl  # noqa: E402
from ttsizer.utils.paths import Paths  # noqa: E402


def load_paths(config: str) -> Paths:
    cfg_path = (ROOT / config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return Paths.from_config(cfg, cfg_path.parent.parent)


def vod_records(paths: Paths, vod_ids):
    records = read_jsonl(paths.vod_index)
    return [r for r in records if not vod_ids or r["vod_id"] in vod_ids]


def candidates(paths: Paths, vod_ids, n: int) -> int:
    rows = []
    for vod in vod_records(paths, vod_ids):
        vod_id = vod["vod_id"]
        if not paths.scores("emo", vod_id).exists():
            continue
        segs = read_jsonl(paths.segments(vod_id))
        main_spk = Counter(s["speaker"] for s in segs if s["speaker"]).most_common(1)
        main_spk = main_spk[0][0] if main_spk else None
        ac = read_jsonl(paths.scores("acoustic", vod_id))
        ced = read_jsonl(paths.scores("ced", vod_id))
        emo = read_jsonl(paths.scores("emo", vod_id))
        for s, a, c, e in zip(segs, ac, ced, emo):
            ok = (s["speaker"] == main_spk and 3.0 <= s["duration"] <= 10.0 and a["clipping_ratio"] == 0
                  and c["laughter"] < 0.05 and c["music"] < 0.10 and c["singing"] < 0.05 and c["speech"] >= 0.60)
            if ok:
                rows.append((c["speech"], e["scores"]["neutral"], vod, s))
    rows.sort(key=lambda r: -r[0])
    out_dir = paths.reports_dir / "centroid" / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["selected\tclip_id\tvod_id\tstart\tend\tced_speech\temo_neutral\tfile"]
    for speech, neutral, vod, s in rows[:n]:
        src = paths.input_dir / vod["source_file"]
        sr = sf.info(str(src)).samplerate
        data, _ = sf.read(str(src), start=round(s["start"] * sr), stop=round(s["end"] * sr), dtype="float32", always_2d=True)
        dst = out_dir / f"{s['clip_id']}.wav"
        sf.write(str(dst), data.mean(axis=1), sr, subtype="PCM_16")
        lines.append(f"\t{s['clip_id']}\t{vod['vod_id']}\t{s['start']}\t{s['end']}\t{speech:.3f}\t{neutral:.3f}\tcandidates/{dst.name}")
    sel = paths.reports_dir / "centroid" / "selection.tsv"
    atomic_write_text(sel, "\n".join(lines) + "\n")
    print(f"候選 {len(lines) - 1} 句：{out_dir}\n勾選檔：{sel}（第一欄填 x）")
    return 0


def build(paths: Paths, version: str) -> int:
    sel = paths.reports_dir / "centroid" / "selection.tsv"
    rows = [line.split("\t") for line in sel.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    picked = [r for r in rows if r[0].strip().lower() == "x"]
    if not picked:
        print(f"{sel} 沒有勾選任何句子（第一欄填 x）", file=sys.stderr)
        return 1
    import librosa

    embs, f0s, rms = [], [], []
    for _, clip_id, vod_id, *_ in picked:
        segs = read_jsonl(paths.segments(vod_id))
        idx = next(i for i, s in enumerate(segs) if s["clip_id"] == clip_id)
        e = np.load(paths.scores("spk", vod_id))[idx].astype(np.float32)
        embs.append(e / np.linalg.norm(e))
        rms.append(read_jsonl(paths.scores("acoustic", vod_id))[idx]["rms_db"])
        wave, sr = sf.read(str(paths.audio16k(vod_id)), start=round(segs[idx]["start"] * 16000),
                           stop=round(segs[idx]["end"] * 16000), dtype="float32")
        f0, voiced, _ = librosa.pyin(wave, fmin=80, fmax=1000, sr=sr)
        if np.any(voiced):
            f0s.append(float(np.nanmedian(f0[voiced])))
    centroid = np.mean(embs, axis=0).astype(np.float32)
    with atomic_output(paths.centroid) as tmp:
        np.save(tmp, centroid)
    meta = {"version": version, "clips": [r[1] for r in picked], "count": len(picked),
            "f0_median_hz": round(float(np.median(f0s)), 1) if f0s else None, "rms_db_median": round(float(np.median(rms)), 2)}
    atomic_write_text(paths.centroid.with_suffix(".json"), json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"基準聲紋 {version}：{len(picked)} 句 → {paths.centroid}；{meta}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--vod", nargs="*", default=None)
    c.add_argument("--n", type=int, default=60)
    b = sub.add_parser("build")
    b.add_argument("--version", required=True)
    args = parser.parse_args()
    paths = load_paths(args.config)
    if args.cmd == "candidates":
        return candidates(paths, args.vod, args.n)
    return build(paths, args.version)


if __name__ == "__main__":
    sys.exit(main())
