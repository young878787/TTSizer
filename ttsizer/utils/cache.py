"""快取：參數雜湊＋完成標記（.done）＋原子寫入。

- 每個 VOD 每個階段一個 `cache/_state/<stage>/<vod_id>.done`，內容記錄該次的快取鍵。
- 快取鍵＝雜湊（階段名、階段參數、模型識別、上游階段的快取鍵），所以上游任一改變，
  只會讓該 VOD 的該階段與下游失效（下游鍵跟著變）。
- 寫入一律先寫暫存檔再改名；中斷時不會留下 .done，也不會留下半成品。
"""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

from ttsizer.utils.paths import Paths


def params_hash(obj: Any) -> str:
    """穩定的 JSON 雜湊（鍵排序），取前 16 個 hex。"""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def stage_key(stage: str, params: Dict[str, Any], upstream_key: Optional[str], models: Optional[Dict[str, str]] = None) -> str:
    return params_hash({"stage": stage, "params": params, "models": models or {}, "upstream": upstream_key})


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """產生同目錄的暫存路徑（保留副檔名，ffmpeg／numpy 才認得格式）；成功才改名成正式檔。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    tmp.unlink(missing_ok=True)
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    with atomic_output(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    atomic_write_text(path, "".join(line + "\n" for line in lines))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: Path, limit: Optional[int] = None) -> str:
    """整檔（或前 limit 個 byte）的 sha256。"""
    h = hashlib.sha256()
    remaining = limit
    with open(path, "rb") as f:
        while remaining is None or remaining > 0:
            chunk = f.read(1 << 20 if remaining is None else min(1 << 20, remaining))
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


class StageCache:
    """管理 `cache/_state/` 的完成標記與模型識別。"""

    def __init__(self, paths: Paths):
        self.paths = paths
        self._model_memo_path = paths.cache_dir / "_state" / "model_hashes.json"

    def done_key(self, stage: str, vod_id: str) -> Optional[str]:
        marker = self.paths.state(stage, vod_id)
        if not marker.exists():
            return None
        return json.loads(marker.read_text(encoding="utf-8")).get("key")

    def is_done(self, stage: str, vod_id: str, key: str, outputs: Iterable[Path] = ()) -> bool:
        return self.done_key(stage, vod_id) == key and all(p.exists() for p in outputs)

    def mark_done(self, stage: str, vod_id: str, key: str, info: Optional[Dict[str, Any]] = None) -> None:
        atomic_write_text(self.paths.state(stage, vod_id), json.dumps({"key": key, **(info or {})}, ensure_ascii=False))

    def invalidate(self, stage: str, vod_id: str) -> None:
        self.paths.state(stage, vod_id).unlink(missing_ok=True)

    def run(self, stage: str, vod_id: str, key: str, outputs: List[Path], fn: Callable[[], Optional[Dict[str, Any]]]) -> bool:
        """命中就略過回傳 False；否則先刪舊標記、執行 fn、確認產物存在後寫標記，回傳 True。"""
        if self.is_done(stage, vod_id, key, outputs):
            return False
        self.invalidate(stage, vod_id)
        info = fn() or {}
        missing = [str(p) for p in outputs if not p.exists()]
        if missing:
            raise RuntimeError(f"{stage}/{vod_id} 執行完但缺少產物：{missing}")
        self.mark_done(stage, vod_id, key, info)
        return True

    def model_id(self, path: Path) -> str:
        """模型識別＝相對路徑＋權重內容雜湊；以（大小、mtime）記憶，權重不變就不重算。"""
        files = sorted(p for p in ([path] if path.is_file() else path.rglob("*")) if p.is_file())
        if not files:
            raise FileNotFoundError(f"找不到模型權重：{path}")
        memo: Dict[str, Any] = {}
        if self._model_memo_path.exists():
            memo = json.loads(self._model_memo_path.read_text(encoding="utf-8"))
        parts = []
        changed = False
        for f in files:
            st = f.stat()
            entry = memo.get(str(f))
            if not entry or entry["size"] != st.st_size or entry["mtime_ns"] != st.st_mtime_ns:
                entry = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": file_sha256(f)}
                memo[str(f)] = entry
                changed = True
            parts.append((f.relative_to(path).as_posix() if path.is_dir() else f.name, entry["sha256"]))
        if changed:
            atomic_write_text(self._model_memo_path, json.dumps(memo, indent=1))
        return f"{path.name}:{params_hash(parts)}"
