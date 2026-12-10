"""三個固定目錄（AI_models/、cache/、output/）與輸入資料夾的路徑配置。

所有產物都以 ASCII 的 vod_id／clip_id 命名，避開 Windows 路徑長度與編碼問題。
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class Paths:
    root: Path
    input_dir: Path
    models_dir: Path
    cache_dir: Path
    output_dir: Path

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], root: Path) -> "Paths":
        section = cfg.get("paths") or {}
        missing = [k for k in ("input_dir", "models_dir", "cache_dir", "output_dir") if not section.get(k)]
        if missing:
            raise ValueError(f"config 'paths' 缺少欄位：{missing}")

        def resolve(value: str) -> Path:
            p = Path(value)
            return p if p.is_absolute() else (root / p).resolve()

        return cls(
            root=root,
            input_dir=resolve(section["input_dir"]),
            models_dir=resolve(section["models_dir"]),
            cache_dir=resolve(section["cache_dir"]),
            output_dir=resolve(section["output_dir"]),
        )

    # --- cache/ ---
    @property
    def vod_index(self) -> Path:
        return self.cache_dir / "vod_index.jsonl"

    def audio16k(self, vod_id: str) -> Path:
        return self.cache_dir / "audio16k" / f"{vod_id}.wav"

    def diar(self, vod_id: str) -> Path:
        return self.cache_dir / "diar" / f"{vod_id}.rttm"

    def segments(self, vod_id: str) -> Path:
        return self.cache_dir / "segments" / f"{vod_id}.jsonl"

    def scores(self, kind: str, vod_id: str) -> Path:
        suffix = ".npy" if kind == "spk" else ".jsonl"
        return self.cache_dir / "scores" / kind / f"{vod_id}{suffix}"

    def state(self, stage: str, vod_id: str) -> Path:
        return self.cache_dir / "_state" / stage / f"{vod_id}.done"

    # --- output/ ---
    def clip(self, vod_id: str, clip_id: str) -> Path:
        return self.output_dir / "clips" / vod_id / f"{clip_id}.wav"

    @property
    def metadata_dir(self) -> Path:
        return self.output_dir / "metadata"

    @property
    def manifests_dir(self) -> Path:
        return self.output_dir / "manifests"

    @property
    def categorized_dir(self) -> Path:
        return self.output_dir / "categorized"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def centroid(self) -> Path:
        return self.metadata_dir / "target_speaker_centroid.npy"

    def model(self, name: str) -> Path:
        return self.models_dir / name
