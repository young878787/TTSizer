# 測試

現行規則以此為準（[ADR 0001](../decisions/0001-docs-structure.md)）。

## 指令

| 層級 | 什麼時候 | 指令 |
|---|---|---|
| L0 | 改了哪個模組就跑對應測試 | `uv run pytest tests/test_<模組>.py` |
| L1／L2 | commit 前（全部離線，不需 GPU、約 2 秒） | `uv run pytest` |
| lint | commit 前，必須 0 違規 | `bash D:/Rushia_on/scripts/lint.sh TTSizer` |

| 測試檔 | 涵蓋 |
|---|---|
| `tests/test_register.py` | vod_id 穩定、只追加；指紋隨內容改變；改名沿用 ID（計畫 V1） |
| `tests/test_cache.py` | 快取命中、參數改變只重跑該階段與下游、中斷不留 .done（V2） |
| `tests/test_standardize.py` | ffmpeg 轉 16 kHz mono、降混係數、快取命中（需 ffmpeg） |
| `tests/test_segment.py` | 重疊扣除四種位置（V3）、片段長度 1.5–15 秒且長段切開（V4） |
| `tests/test_score.py` | 聲學指標、CED 長片段切塊 |
| `tests/test_asr_ja.py` | 文字指標、門檻選片、只補跑新進入範圍的片段、長度分桶 |
| `tests/test_classify.py` | §1.5 每條門檻的邊界兩側與優先順序（V5） |
| `tests/test_bench.py` | 調優的等價判定（R9） |

## CI 沒跑的部分

- CI（`.github/workflows/lint.yml`）只跑 ruff 與 ast-grep，**不跑 pytest**：CI 綠燈 ≠ 測試通過。
- 真實模型與 GPU 的驗收（計畫 §3.2 R1–R10）只能在本機執行，見下節。

## 實測程序（本機、需 GPU）

1. `uv run python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability())"`：版本含 `cu128`、輸出 `(12, 0)`。
2. 對測試場次（`v008` 單人、`v014` 連動）設定 `pipeline_control.vod_ids`，端到端執行 `uv run python -m ttsizer.main`。
3. 檢查 `output/reports/bench/*.jsonl`（VRAM 峰值 < 15 GB）與 `output/reports/summary.json`。
4. 改分類門檻或基準聲紋後，只跑 `run_only_stage: export_classify`；`output/clips/` 檔案數不應改變。
