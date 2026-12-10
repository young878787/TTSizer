"""每個階段的量測：牆鐘時間、RTF、處理速度、VRAM 峰值、GPU／CPU 平均使用率。

結果附加到 `output/reports/bench/<performance 設定雜湊>.jsonl`（計畫 §1.8）。
- VRAM：torch.cuda.max_memory_allocated（只在本程序已初始化 CUDA 時讀，不會為了量測去初始化 CUDA）
  ＋ nvidia-smi 每秒取樣（含其他程序的用量，另記開始時的基準值）。
- CPU：本程序的 user+system 時間 ÷ 牆鐘 ÷ 邏輯核心數（不含 ffmpeg 等子程序）。
"""
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ttsizer.utils.cache import params_hash

SMI_CMD = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]


def _query_smi() -> Optional[tuple]:
    try:
        out = subprocess.run(SMI_CMD, capture_output=True, text=True, timeout=5, check=True).stdout
        mem, util = out.strip().splitlines()[0].split(",")
        return float(mem), float(util)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _torch_cuda_ready():
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return torch


class _SmiSampler(threading.Thread):
    def __init__(self, interval: float):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: List[tuple] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            s = _query_smi()
            if s is not None:
                self.samples.append(s)
            self._stop_event.wait(self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=10)


class StageBench:
    """`with StageBench(...) as b: ...; b.audio_sec = 秒數`，離開時寫一行量測紀錄。"""

    def __init__(self, reports_dir: Path, performance: Dict[str, Any], stage: str, vod_ids: List[str],
                 sample_interval: float = 1.0):
        self.config_hash = params_hash(performance)
        self.out_path = reports_dir / "bench" / f"{self.config_hash}.jsonl"
        self.performance = performance
        self.stage = stage
        self.vod_ids = vod_ids
        self.sample_interval = sample_interval
        self.audio_sec = 0.0
        self.record: Dict[str, Any] = {}

    def __enter__(self) -> "StageBench":
        torch = _torch_cuda_ready()
        if torch is not None:
            torch.cuda.reset_peak_memory_stats()
        self._smi_base = _query_smi()
        self._sampler = _SmiSampler(self.sample_interval)
        self._sampler.start()
        self._cpu0 = os.times()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        wall = time.perf_counter() - self._t0
        cpu1 = os.times()
        self._sampler.stop()
        cpu_sec = (cpu1.user - self._cpu0.user) + (cpu1.system - self._cpu0.system)
        torch = _torch_cuda_ready()
        samples = self._sampler.samples
        self.record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "stage": self.stage,
            "config_hash": self.config_hash,
            "performance": self.performance,
            "vod_ids": self.vod_ids,
            "ok": exc_type is None,
            "wall_sec": round(wall, 3),
            "audio_sec": round(self.audio_sec, 3),
            "rtf": round(wall / self.audio_sec, 5) if self.audio_sec > 0 else None,
            "speed_x": round(self.audio_sec / wall, 2) if self.audio_sec > 0 and wall > 0 else None,
            "vram_peak_torch_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch is not None else None,
            "vram_smi_base_mb": self._smi_base[0] if self._smi_base else None,
            "vram_peak_smi_mb": max(s[0] for s in samples) if samples else None,
            "gpu_util_avg": round(sum(s[1] for s in samples) / len(samples), 1) if samples else None,
            "cpu_util_avg": round(100.0 * cpu_sec / wall / (os.cpu_count() or 1), 1) if wall > 0 else None,
        }
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.record, ensure_ascii=False) + "\n")
