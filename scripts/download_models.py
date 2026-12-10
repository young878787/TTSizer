"""把管線用到的全部模型權重下載到 AI_models/（docs/plans/active/2026-12-10-local-ja-vod-pipeline.md §1.2、§1.3）。

用法（repo 根目錄）：uv run python scripts/download_models.py [--only pyannote,ced,...]

- 權重一律寫到明確的 local_dir，不依賴家目錄的 HF cache，也不寫入環境變數。
- pyannote 是 gated 模型：token 依序取 .env 的 HF_TOKEN、huggingface_hub 已登入的 token。
- 已存在的檔案會略過，可重複執行。
"""
import argparse
import shutil
import sys
from importlib import resources
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "AI_models"

CAMPPLUS_REPO = "csukuangfj/speaker-embedding-models"
CAMPPLUS_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def read_env_token() -> str | None:
    """只讀 repo 根目錄 .env 的 HF_TOKEN；不寫入程序環境。"""
    env = ROOT / ".env"
    if not env.exists():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "HF_TOKEN":
            return value.strip().strip('"').strip("'") or None
    return None


def download_pyannote(token: str | None) -> None:
    base = MODELS / "pyannote"
    seg = base / "segmentation-3.0"
    emb = base / "wespeaker-voxceleb-resnet34-LM"
    pipe = base / "speaker-diarization-3.1"
    snapshot_download("pyannote/segmentation-3.0", local_dir=seg, token=token,
                      allow_patterns=["config.yaml", "pytorch_model.bin"])
    snapshot_download("pyannote/wespeaker-voxceleb-resnet34-LM", local_dir=emb, token=token,
                      allow_patterns=["config.yaml", "pytorch_model.bin"])
    snapshot_download("pyannote/speaker-diarization-3.1", local_dir=pipe, token=token,
                      allow_patterns=["config.yaml"])
    # 把 pipeline 設定裡的 HF repo id 改成本機權重路徑，執行期不需網路與 token
    cfg = yaml.safe_load((pipe / "config.yaml").read_text(encoding="utf-8"))
    cfg["pipeline"]["params"]["segmentation"] = str((seg / "pytorch_model.bin").resolve())
    cfg["pipeline"]["params"]["embedding"] = str((emb / "pytorch_model.bin").resolve())
    (base / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def download_silero_vad(token: str | None) -> None:
    dst = MODELS / "silero_vad" / "silero_vad.onnx"
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = resources.files("silero_vad.data").joinpath("silero_vad.onnx")
    with resources.as_file(src) as path:
        shutil.copyfile(path, dst)


def download_campplus(token: str | None) -> None:
    hf_hub_download(CAMPPLUS_REPO, CAMPPLUS_FILE, local_dir=MODELS / "campplus", token=token)


def download_ced(token: str | None) -> None:
    snapshot_download("mispeech/ced-base", local_dir=MODELS / "ced", token=token,
                      allow_patterns=["config.json", "model.onnx", "preprocessor_config.json"])


def download_emotion2vec(token: str | None) -> None:
    snapshot_download("emotion2vec/emotion2vec_plus_large", local_dir=MODELS / "emotion2vec_plus_large",
                      token=token, allow_patterns=["config.yaml", "configuration.json", "model.pt", "tokens.txt"])


def download_qwen3_asr(token: str | None) -> None:
    snapshot_download("neosophie/Qwen3-ASR-1.7B-JA", local_dir=MODELS / "qwen3_asr_1.7b_ja", token=token)


TASKS = {
    "pyannote": download_pyannote,
    "silero_vad": download_silero_vad,
    "campplus": download_campplus,
    "ced": download_ced,
    "emotion2vec": download_emotion2vec,
    "qwen3_asr": download_qwen3_asr,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="", help=f"逗號分隔，可選：{','.join(TASKS)}")
    args = parser.parse_args()
    names = [n for n in args.only.split(",") if n] or list(TASKS)
    unknown = [n for n in names if n not in TASKS]
    if unknown:
        print(f"未知的模型：{unknown}", file=sys.stderr)
        return 2
    token = read_env_token()  # None 時 huggingface_hub 會用已登入的 token
    for name in names:
        print(f"== {name}")
        TASKS[name](token)
    print(f"完成：{MODELS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
