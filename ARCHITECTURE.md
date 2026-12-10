# 架構

全本機的日文直播語音清洗與分類管線。計畫：`docs/plans/active/2026-12-10-local-ja-vod-pipeline.md`。

**目標：單一主播純淨度、一次處理終身免重跑、吃滿 16 GB 顯卡。** 第一期先求穩定跑通，效能參數全部放在 `config.yaml` 的 `performance:`，第二期只改設定不改程式。

## 分層

| 層 | 模組 | 職責 |
|---|---|---|
| 編排 | `ttsizer/main.py` | `STAGES` 順序、`start_stage`／`end_stage`／`run_only_stage`、`vod_ids` 篩選、每階段量測 |
| 階段 | `ttsizer/core/register.py` | S0：掃輸入頂層 `*.wav`，分配只追加的 ASCII `vod_id`，指紋＝大小＋mtime＋前 1 MB 雜湊 |
| | `ttsizer/core/standardize.py` | S1：ffmpeg 轉 16 kHz mono PCM_16（不做響度正規化） |
| | `ttsizer/core/diarize.py` | S2：Pyannote 3.1（記憶體張量輸入）→ RTTM |
| | `ttsizer/core/segment.py` | S3：Silero-VAD（ONNX CPU）、切除重疊、換語者切開、1.5–15 秒片段索引 |
| | `ttsizer/core/score.py` | S4：DataLoader 讀片段；CAM++／CED（ORT CUDA EP）、emotion2vec+（FunASR）、聲學指標 |
| | `ttsizer/core/asr_ja.py` | S5：Qwen3-ASR-1.7B-JA，只轉錄 `spk_sim >= 0.50`，以 clip_id 快取 |
| | `ttsizer/core/export_classify.py` | S6：切片匯出、總表、分類規則、清單、hardlink、報告（純 CPU，不載入模型） |
| 共用 | `ttsizer/utils/paths.py` | `AI_models/`、`cache/`、`output/` 的路徑配置 |
| | `ttsizer/utils/cache.py` | 快取鍵（參數＋模型識別＋上游鍵）、`.done` 完成標記、原子寫入 |
| | `ttsizer/utils/bench.py` | 每階段牆鐘、RTF、VRAM 峰值、GPU／CPU 使用率 |
| | `ttsizer/utils/logger.py` | logging 設定（沿用上游） |
| 工具 | `scripts/download_models.py` | 權重下載到 `AI_models/` |
| | `scripts/build_centroid.py` | S4a：基準聲紋候選與建立 |
| | `scripts/bench.py` | 第二期參數調優 |
| | `scripts/listen_ui.py` | 試聽抽查網頁（標準函式庫，只綁 127.0.0.1），標記寫 `output/reports/listening/review.jsonl` |

依賴只往下：`main` → `core` → `utils`；`core` 之間不互相 import。GPU 套件（torch、onnxruntime、funasr、pyannote、qwen_asr）只在階段函式內延遲 import，所以 S6 與測試不會初始化 CUDA。

## 快取與重跑

- 快取鍵＝雜湊（階段參數、模型識別、上游階段鍵）；上游任一改變只讓該 VOD 的該階段及下游失效。
- `performance:` 與分類門檻不進快取鍵：調效能或門檻不會讓既有結果失效。
- S5 以 clip_id 為單位快取：放寬 `spk_sim_min` 或換基準聲紋時只補跑新進入範圍的片段。
- S6 每次重算 `cos_sim` 與分類、重建 `categorized/`；切片已存在就跳過。

## 已知限制（2026-12-10 實測）

- `onnxruntime-gpu` 必須 < 1.27（1.27 起預設建置為 CUDA 13，torch cu128 提供 CUDA 12.8 DLL）。
- CED 的 ONNX 只接受約 10.2 秒以內的輸入，`score.py` 對較長片段切塊後平均。
- Pyannote 3.x checkpoint 需以 `torch.serialization.safe_globals` 白名單載入（torch ≥ 2.6 預設 `weights_only=True`）。
