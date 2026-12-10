#!/usr/bin/env python3
"""TTSizer 管線編排：依 STAGES 順序執行，支援 start_stage／end_stage／run_only_stage。

用法：uv run python -m ttsizer.main --config configs/config.yaml
"""
import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from ttsizer.core import asr_ja, diarize, export_classify, score, segment, standardize
from ttsizer.core.register import active_vods, register
from ttsizer.utils.bench import StageBench
from ttsizer.utils.cache import read_jsonl
from ttsizer.utils.logger import get_logger, initialize_logging
from ttsizer.utils.paths import Paths

logger: Optional[logging.Logger] = None

# Define the order of pipeline stages
STAGES = [
    "register",
    "standardize",
    "diarize",
    "segment",
    "score",
    "asr",
    "export_classify",
]

StageRunner = Callable[[Dict[str, Any], Paths, List[Dict[str, Any]]], float]


class PipelineOrchestrator:
    """Manages and executes the TTSizer processing pipeline stages."""

    def __init__(self, cfg_path: Path):
        self.cfg_path = cfg_path.resolve()
        self.root = self.cfg_path.parent.parent
        with open(self.cfg_path, "r", encoding="utf-8") as f:
            self.cfg: Dict[str, Any] = yaml.safe_load(f)
        self.paths = Paths.from_config(self.cfg, self.root)
        self.pipeline_control = self.cfg.get("pipeline_control") or {}
        self.performance = self.cfg.get("performance") or {}
        # register 另外處理（產生 VOD 清單），其餘階段都是 runner(cfg, paths, vods) -> 處理的音訊秒數
        self.runners: Dict[str, StageRunner] = {
            "standardize": standardize.run,
            "diarize": diarize.run,
            "segment": segment.run,
            "score": score.run,
            "asr": asr_ja.run,
            "export_classify": export_classify.run,
        }

    def _active_stages(self) -> List[str]:
        run_only = self.pipeline_control.get("run_only_stage")
        start_stage = self.pipeline_control.get("start_stage")
        end_stage = self.pipeline_control.get("end_stage")
        for name in (run_only, start_stage, end_stage):
            if name and name not in STAGES:
                raise ValueError(f"pipeline_control 的階段名稱無效：'{name}'，可用：{STAGES}")
        if run_only:
            return [run_only]
        start_index = STAGES.index(start_stage) if start_stage else 0
        end_index = STAGES.index(end_stage) if end_stage else len(STAGES) - 1
        if start_index > end_index:
            raise ValueError("start_stage cannot be after end_stage.")
        return STAGES[start_index : end_index + 1]

    def _vods(self, run_register: bool) -> List[Dict[str, Any]]:
        if run_register:
            with StageBench(self.paths.reports_dir, self.performance, "register", []):
                records = register(self.paths)
        else:
            records = read_jsonl(self.paths.vod_index)
            if not records:
                raise FileNotFoundError(f"{self.paths.vod_index} 不存在或是空的，請先執行 register 階段")
        return active_vods(self.paths, records, self.pipeline_control.get("vod_ids"))

    def run(self) -> bool:
        """Runs the configured pipeline stages; returns False when a stage fails."""
        active_stages = self._active_stages()
        logger.info(f"Executing stages: {active_stages}")
        vods = self._vods("register" in active_stages)
        vod_ids = [v["vod_id"] for v in vods]
        logger.info(f"VOD：{len(vods)} 場 {vod_ids}")

        for stage_key in active_stages:
            if stage_key == "register":
                continue
            runner = self.runners.get(stage_key)
            if runner is None:
                logger.warning(f"Runner for stage '{stage_key}' not implemented.")
                continue
            logger.info(f"--- Running Stage: {stage_key} ---")
            try:
                with StageBench(self.paths.reports_dir, self.performance, stage_key, vod_ids) as bench:
                    bench.audio_sec = runner(self.cfg, self.paths, vods)
            except Exception as e:
                logger.error(f"Error during execution of stage '{stage_key}': {e}", exc_info=True)
                logger.error(f"Pipeline execution halted due to error in stage '{stage_key}'.")
                return False
            logger.info(f"--- Stage {stage_key} complete：{bench.record} ---")
        logger.info("TTSizer pipeline finished!")
        return True


def main() -> int:
    """Main entry point for the TTSizer pipeline execution."""
    global logger
    parser = argparse.ArgumentParser(description="TTSizer local JA VOD pipeline")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        print(f"Configuration file {cfg_path} was not found. Exiting.", file=sys.stderr)
        return 1
    os.chdir(cfg_path.parent.parent)

    initialize_logging(str(cfg_path))
    logger = get_logger("orchestrator")
    try:
        logger.info(f"Starting TTSizer pipeline with config: {cfg_path}")
        return 0 if PipelineOrchestrator(cfg_path).run() else 1
    except (ValueError, FileNotFoundError) as e:
        logger.critical(f"Pipeline halted due to a configuration or setup error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
