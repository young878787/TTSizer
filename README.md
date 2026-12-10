# TTSizer（本機日文直播語音清洗與分類管線）

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

以 [taresh18/TTSizer](https://github.com/taresh18/TTSizer) 為骨架，改成**全本機**處理日文直播錄音（已分離人聲的 `*_(Vocals).wav`）：
切除多人重疊音、以聲紋鎖定單一主播、評分並歸檔成 `neutral`（T1–T3）／`screaming`／`singing`／`rejected`。
中間結果與模型原始輸出（含聲紋 embedding）都會快取，調門檻、換基準聲紋、重新分類都不需重跑 GPU。

## 流程

```mermaid
flowchart TD
    Register["S0 register<br/>登記 vod_id"] --> Standardize["S1 standardize<br/>16 kHz mono"]
    Standardize --> Diarize["S2 diarize<br/>Pyannote 3.1"]
    Diarize --> Segment["S3 segment<br/>Silero-VAD，切除重疊，1.5–15 秒"]
    Segment --> Score["S4 score<br/>CAM++／CED／emotion2vec+"]
    Score --> Centroid["S4a 基準聲紋<br/>scripts/build_centroid.py（一次）"]
    Centroid --> Asr["S5 asr<br/>Qwen3-ASR-1.7B-JA"]
    Asr --> Export["S6 export_classify<br/>切片、分類、清單、hardlink、報告"]
```

## 需求

- Windows 10/11、NVIDIA GPU（開發環境：RTX 5060 Ti 16 GB，CUDA 12.8 build 的 PyTorch）
- [`uv`](https://docs.astral.sh/uv/)、`ffmpeg`（在 PATH 中）
- Hugging Face 帳號：pyannote 是 gated 模型，需先在模型頁同意條款，並 `huggingface-cli login` 或在 `.env` 寫 `HF_TOKEN`

## 安裝

```bash
uv sync                                         # 建 .venv（Python 3.11，torch cu128）
uv run python scripts/download_models.py        # 權重下載到 AI_models/（約 6.5 GB）
```

## 設定

編輯 `configs/config.yaml`：

- `paths.input_dir`：輸入資料夾（唯讀，只掃頂層 `*.wav`）
- `pipeline_control`：`start_stage`／`end_stage`／`run_only_stage`、`vod_ids`（只處理指定場次）
- `performance`：batch、worker 數、ORT 後端等效能參數
- `classify`：分類門檻（改完只需重跑 `export_classify`）

## 執行

```bash
# 1. S0–S4（第一次需跑到 score）
uv run python -m ttsizer.main --config configs/config.yaml    # 先把 end_stage 設成 "score"

# 2. 建立基準聲紋（只需一次）
uv run python scripts/build_centroid.py candidates --vod v008 --n 60
#    試聽 output/reports/centroid/candidates/，在 selection.tsv 第一欄填 x 勾選 20–30 句
uv run python scripts/build_centroid.py build --version c1

# 3. S5–S6
uv run python -m ttsizer.main --config configs/config.yaml    # start_stage: "asr"

# 4. 試聽抽查（瀏覽器開 http://127.0.0.1:8765/，標記存 output/reports/listening/review.jsonl）
uv run python scripts/listen_ui.py
```

## 目錄

| 目錄 | 內容 |
|---|---|
| `AI_models/` | 模型權重 |
| `cache/` | 中間產物（16 kHz 音檔、RTTM、片段索引、各模型分數、完成標記）；可整個刪掉重建 |
| `output/clips/` | 唯一一份實體切片（44.1 kHz mono PCM_16） |
| `output/metadata/` | `master_metadata.jsonl`、基準聲紋 |
| `output/manifests/` | 各類清單（`audio_path\|text`） |
| `output/categorized/` | 分類資料夾（hardlink，每次重建） |
| `output/reports/` | 統計、抽聽清單、各階段量測（`bench/`） |

## 開發

```bash
uv run pytest                                   # 離線測試，不需 GPU
bash D:/Rushia_on/scripts/lint.sh TTSizer       # lint 全套
uv run python scripts/bench.py                  # 第二期參數調優
```

## 授權與出處

Apache License 2.0，見 [LICENSE](LICENSE)。管線骨架來自 [taresh18/TTSizer](https://github.com/taresh18/TTSizer)。

使用的模型：[pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)、
[Silero VAD](https://github.com/snakers4/silero-vad)、
[3D-Speaker CAM++](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced)（ONNX 取自 [sherpa-onnx](https://huggingface.co/csukuangfj/speaker-embedding-models)）、
[CED-Base](https://huggingface.co/mispeech/ced-base)、
[emotion2vec+ large](https://huggingface.co/emotion2vec/emotion2vec_plus_large)、
[neosophie/Qwen3-ASR-1.7B-JA](https://huggingface.co/neosophie/Qwen3-ASR-1.7B-JA)。
