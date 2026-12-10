"""S0 register：掃輸入資料夾頂層 *.wav，分配穩定的 ASCII vod_id。

- 新檔依檔名排序後依序分配 v001、v002…，只追加不重排；已發的 ID 永不改變。
- 指紋＝大小＋mtime＋前 1 MB 的 sha256；同名檔指紋改變時更新指紋（下游快取跟著失效）。
- 找不到同名紀錄時，若指紋與某筆「原檔已不存在」的紀錄相同，視為改名，沿用原 ID。
- 只讀輸入資料夾，絕不寫入。
"""
import logging
from pathlib import Path
from typing import Any, Dict, List

from ttsizer.utils.cache import file_sha256, params_hash, read_jsonl, write_jsonl
from ttsizer.utils.paths import Paths

logger = logging.getLogger("register")

HEAD_BYTES = 1 << 20


def fingerprint(path: Path) -> Dict[str, Any]:
    st = path.stat()
    head = file_sha256(path, limit=HEAD_BYTES)
    return {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "head_sha256": head,
        "fingerprint": params_hash([st.st_size, st.st_mtime_ns, head]),
    }


def scan_inputs(input_dir: Path) -> List[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"輸入資料夾不存在：{input_dir}")
    return sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def register(paths: Paths) -> List[Dict[str, Any]]:
    """更新 `cache/vod_index.jsonl`，回傳全部紀錄（依 vod_id 排序）。"""
    records = read_jsonl(paths.vod_index)
    by_name = {r["source_file"]: r for r in records}
    next_num = max((int(r["vod_id"][1:]) for r in records), default=0) + 1
    files = scan_inputs(paths.input_dir)
    present = {p.name for p in files}

    for path in files:
        fp = fingerprint(path)
        rec = by_name.get(path.name)
        if rec is not None:
            if rec["fingerprint"] != fp["fingerprint"]:
                logger.warning(f"{rec['vod_id']} 來源檔已變更，下游快取將失效：{path.name}")
                rec.update(fp)
            continue
        renamed = next((r for r in records if r["fingerprint"] == fp["fingerprint"] and r["source_file"] not in present), None)
        if renamed is not None:
            logger.info(f"{renamed['vod_id']} 改名：{renamed['source_file']} → {path.name}")
            del by_name[renamed["source_file"]]
            renamed["source_file"] = path.name
            by_name[path.name] = renamed
            continue
        rec = {"vod_id": f"v{next_num:03d}", "source_file": path.name, **fp}
        next_num += 1
        records.append(rec)
        by_name[path.name] = rec
        logger.info(f"新登記 {rec['vod_id']}：{path.name}")

    records.sort(key=lambda r: r["vod_id"])
    write_jsonl(paths.vod_index, records)
    return records


def active_vods(paths: Paths, records: List[Dict[str, Any]], vod_ids: List[str] | None) -> List[Dict[str, Any]]:
    """目前來源檔存在的紀錄；有指定 vod_ids 時只留指定的。"""
    selected = [r for r in records if (paths.input_dir / r["source_file"]).exists()]
    if vod_ids:
        unknown = set(vod_ids) - {r["vod_id"] for r in selected}
        if unknown:
            raise ValueError(f"pipeline_control.vod_ids 有未登記或來源已不存在的 ID：{sorted(unknown)}")
        selected = [r for r in selected if r["vod_id"] in set(vod_ids)]
    return selected
