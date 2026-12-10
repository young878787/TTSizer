# 把 TTSizer 改成全本機的日文直播語音清洗與分類管線

狀態：**進行中**。使用者 2026-12-10 確認：輸入已是人聲，不重做人聲分離；片段長度 1.5–15 秒；環境改用 Windows 上由 `uv` 管理的 Python；輸出切片 44.1 kHz mono PCM_16；移除被取代的上游模組（含人聲分離、抽音、響度正規化相關程式碼，清單見 §1.9）；CED 與 emotion2vec+ 對全部片段都跑；聽檢（§3.3）與調優等價性（R9）的通過標準採用 Claude 建議值；GPU 策略改為「先求穩跑通，再量測調優找最佳解」（§1.8）；其餘依建議（hardlink、ASCII `vod_id`、快取設計、兩期並行）。

## 0. 問題

目標：針對**日文直播錄音（VOD）**（少量英文混說、多人連動／遊戲語音干擾、唱歌與尖叫），以 `taresh18/TTSizer` 為骨架，改成：

1. **全本機**：不依賴 Gemini 等外部 API。
2. **單一主播純淨度**：重疊音直接切除＋`CAM++` 聲紋鎖定。
3. **一次處理、終身免重跑**：中間結果與模型原始輸出（含聲紋 embedding）都存下來；調門檻、換基準聲紋、重新分類都不需重跑 GPU。
4. **分類歸檔**：`neutral`（T1–T3）、`screaming`、`singing`、`rejected`。
5. **吃滿 16 GB 顯卡**：能並行就並行；串行階段用 GPU，小模型改用 ONNX Runtime。

現況與限制（2026-12-10 實測）：

| 項目 | 實測值 | 影響 |
| :--- | :--- | :--- |
| 輸入資料 | `D:\Rushia_new\data\audio\wav\雜談`：頂層 59 個 `.wav`＋1 個 `benchmark/` 子資料夾，約 97 GB | 寫死在 `configs/config.yaml` 的 `input_dir`；**唯讀**，只掃頂層 `*.wav` |
| 音檔格式 | `pcm_s16le`、44.1 kHz、**雙聲道**、單檔約 2 小時（總計約 150 小時） | 分析前轉 mono；匯出用 16-bit 即可 |
| 檔名 | 均為 `…_(Vocals).wav`（已用 UVR 分離人聲）；含日文、全形符號、`⧸`、emoji | **不重做人聲分離**；內部改用 ASCII `vod_id` |
| GPU | RTX 5060 Ti 16 GB（Blackwell，`sm_120`），驅動 610.62 | PyTorch 必須用 `cu128` build |
| 磁碟 | D: 剩約 225 GB | 16 kHz 快取約 17 GB＋切片池約 25–35 GB，足夠 |
| Python／工具 | 系統有 Python 3.11.9、`uv`、`ffmpeg`；無 venv、未裝 torch | 改由 `uv` 管理 Python 與相依 |
| `requirements.txt` | 上游 Linux conda 的 freeze（py3.10、`file:///` 路徑、`cu126`、Gemini、NeMo…） | Windows 無法安裝，改用 `pyproject.toml`＋`uv.lock` 取代 |
| 上游程式 | `ttsizer/core/` 的 7 個階段都針對「影片→英文、Gemini 語者分離」設計 | 階段全部換新，只保留 `main.py` 編排骨架與 `utils/logger.py` |

## 1. 設計

### 1.1 環境（Windows＋uv）

| 項目 | 做法 |
| :--- | :--- |
| Python | `uv python install 3.11`，repo 放 `.python-version`（`3.11`）；`pyproject.toml` 設 `requires-python = ">=3.11,<3.12"`。選 3.11 是因為 pyannote、FunASR、onnxruntime-gpu 的 Windows wheel 在這個版本最齊全 |
| 相依管理 | `pyproject.toml`＋`uv.lock`，刪除上游的 `requirements.txt`；torch／torchaudio 透過 `[tool.uv.index]`（`https://download.pytorch.org/whl/cu128`，`explicit = true`）＋`[tool.uv.sources]` 指定 |
| 主要套件 | `torch`／`torchaudio`（cu128）、`onnxruntime-gpu`、`pyannote.audio`、`funasr`、`silero-vad`、`soundfile`、`numpy`、`pyyaml`、Qwen3-ASR 推論所需套件；dev：`pytest` |
| 執行 | `uv sync` 建 `.venv`；`uv run python -m ttsizer.main --config configs/config.yaml` |
| 秘密資訊 | 只有 pyannote（gated）第一次下載需要 `HF_TOKEN`，由使用者寫進 `.env`；`.env.example` 補欄位；下載後執行期不再需要 |

### 1.2 三個固定目錄（相對 repo 根目錄，全部加入 `.gitignore`）

| 目錄 | 放什麼 | 原則 |
| :--- | :--- | :--- |
| `AI_models/` | 全部模型權重 | 下載腳本把 `local_dir`／`cache_dir` 明確指到這裡；**不寫入環境變數**（lint 規則 `no-environ-write`），也不依賴家目錄的 HF cache |
| `cache/` | 解析／切片的中間產物，**每份只存一次，重跑直接重用** | 可整個刪掉重建；用「參數雜湊＋完成標記」判斷是否命中 |
| `output/` | 唯一一份實體切片、總表、清單、分類連結、報告 | 分類只用 hardlink 與清單，不複製音檔 |

### 1.3 模型與執行後端

| 階段 | 模型 | 任務 | 後端 | 精度 | VRAM 估計（需實測） | 權重位置 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 語者分離 | `Pyannote 3.1` | 多人時間軸、重疊音區間 | PyTorch CUDA | fp32 | 約 2 GB | `AI_models/pyannote/` |
| VAD | `Silero-VAD` | 單人區間切片 | **ONNX Runtime CPU**（模型極小，放 GPU 反而慢） | fp32 | 0 | `AI_models/silero_vad/` |
| 聲紋 | `CAM++`（3D-Speaker） | 192 維 embedding、cosine | **ONNX Runtime CUDA EP**（sherpa-onnx／3D-Speaker 匯出的 `.onnx`） | fp32 | < 1 GB | `AI_models/campplus/` |
| 聲音事件 | `CED-Base`（AudioSet 527） | Speech／Singing／Music／Screaming／Shout／Laughter | **ONNX Runtime CUDA EP** | fp32 | < 1 GB | `AI_models/ced/` |
| 情緒 | `emotion2vec+ large` | 9 類情緒機率 | PyTorch CUDA（FunASR） | fp16 | 約 2 GB | `AI_models/emotion2vec_plus_large/` |
| ASR | `neosophie/Qwen3-ASR-1.7B-JA` | 日英混說轉錄 | PyTorch CUDA | bf16 | 約 5–7 GB（含 batch） | `AI_models/qwen3_asr_1.7b_ja/` |

所有分析模型都吃 **16 kHz mono**，快取只保存一份 16 kHz 長音檔供全部模型共用。

### 1.4 階段（取代上游的 `STAGES`）

```
register → standardize → diarize → segment → score → asr → export_classify
```

| 階段 | 裝置 | 做法 | 產物 |
| :--- | :--- | :--- | :--- |
| **S0 `register`** | CPU | 掃 `input_dir` 頂層 `*.wav`；新檔依序分配 `v001`、`v002`…，**只追加不重排**；以「大小＋mtime＋前 1 MB 雜湊」辨識，檔案改變則讓下游快取失效；**絕不寫入輸入資料夾** | `cache/vod_index.jsonl` |
| **S1 `standardize`** | CPU 6 程序 | `ffmpeg` 轉 16 kHz、mono、PCM_16 WAV（用 WAV 是為了讓下游依 offset 隨機讀片段）；`subprocess` 帶 timeout（lint 規則 `subprocess-needs-timeout`）；**不做響度正規化**（會讓爆麥判斷失準） | `cache/audio16k/<vod_id>.wav` |
| **S2 `diarize`** | GPU | Pyannote 3.1 以記憶體張量 `{"waveform", "sample_rate"}` 輸入（避開 torchaudio I/O 相容問題）；pipeline 設定指向 `AI_models/pyannote/` 本機路徑；同時間 ≥ 2 位語者的區間標為重疊並**直接切除**，不用分離模型硬拆 | `cache/diar/<vod_id>.rttm` |
| **S3 `segment`** | CPU | 只對非重疊區間跑 Silero-VAD，切成 **1.5–15 秒**片段；**只寫索引，不產生音檔**；與 S2 跨 VOD 重疊執行列為第二期調優候選（§1.8） | `cache/segments/<vod_id>.jsonl` |
| **S4 `score`** | GPU＋CPU workers | 一個 DataLoader 依索引讀片段，**同一個 batch 同時餵 CAM++、CED、emotion2vec+**（三模型同時常駐，約 3–4 GB），**全部片段都跑**；聲學指標在 CPU worker 算，`clipping_ratio` 用原始 44.1 kHz 來源檔計算；CAM++ 原始 embedding 也存檔 | `cache/scores/{acoustic,ced,emo}/<vod_id>.jsonl`、`cache/scores/spk/<vod_id>.npy` |
| **S4a 基準聲紋** | CPU | 小工具從 S4 結果列出候選（單人場、`emo_neutral` 高、無笑聲／音樂），使用者試聽並勾選 20–30 句（2–3 分鐘），把已存的 embedding 平均起來；同時統計 F0 中位數與 RMS 基準。只需做一次，不需 GPU | `output/metadata/target_speaker_centroid.npy` |
| **S5 `asr`** | GPU 單獨佔用 | 只跑 `spk_sim >= 0.50` 的片段；批次推論（batch 大小與長度分桶在第二期調優）；計算 CPS、文字長度、英文比例、重複字元；不剔除英文混說；門檻放寬時只補跑新進入範圍的 `clip_id` | `cache/scores/asr/<vod_id>.jsonl` |
| **S6 `export_classify`** | CPU | ① 從原始 44.1 kHz 來源切片，downmix mono、PCM_16，已存在就跳過（範圍＝全部片段，含之後可能歸 rejected 的，所以調門檻不需重新匯出）② 合併總表 ③ 依 §1.5 分類（門檻在 `config.yaml`）④ 輸出清單 ⑤ 清空後重建 `output/categorized/`，用 **hardlink**（不用 symlink：Windows 需系統管理員權限或開發人員模式；hardlink 不需權限，限同一磁碟）⑥ 產生報告與抽聽清單；可用 `run_only_stage: export_classify` 單獨重跑 | `output/` 全部內容 |

**為什麼 CED 與 emotion2vec+ 要對全部片段都跑（2026-12-10 使用者詢問）**

* **不影響分類結果**：每個片段各自推論，結果不受其他片段影響（batch padding 有遮罩，數值差異在 fp16 誤差內）。而且 §1.5 每一類都要求 `spk_sim >= 0.50`，低於門檻的片段不管多了什麼分數都會歸 `rejected`。
* **代價**：只有多花的 GPU 時間與一點儲存空間。單人直播 `spk_sim < 0.50` 的片段預估只佔一小部分，這兩個模型又輕，預估多出的時間在整體中很小；實際比例與耗時記錄在 R5 報告中。
* **好處**：之後調低 `spk_sim` 門檻或更換基準聲紋，不需要補跑 GPU；也能用被拒片段的分數分布來校正聲紋門檻。
* ASR 最貴，仍然只跑 `spk_sim >= 0.50` 的片段，不在此列。

### 1.5 分類規則與 `neutral` 分級

以下門檻為初始值，第一場跑完後依分數分布與抽聽校正（只需重跑 S6）。

**優先順序**

1. **`singing`**：`spk_sim >= 0.50` **且**（`ced_singing >= 0.25` **或** `ced_music >= 0.35`）。輸入已去伴奏，`ced_music` 會偏低，校正時特別檢查「お歌耐久」類直播。
2. **`screaming`**：非 `singing`，`spk_sim >= 0.50` **且**符合任一項：
   * `ced_screaming >= 0.20` 或 `ced_shout >= 0.25`
   * `clipping_ratio >= 0.005`
   * `emo_label` 為 `angry`／`fearful`／`surprised` 且機率 `>= 0.70`（伴隨高 RMS）
3. **`neutral`**：排除上兩類，且 `ced_speech >= 0.60`、`spk_sim >= 0.65`，再分 T1–T3：

| 等級 | 定位 | 聲紋 (`CAM++`) | 情緒與事件 | 聲學與 ASR |
| :--- | :--- | :--- | :--- | :--- |
| **T1** 黃金底模級 | 純平和聊天，底模／第一階段 LoRA 首選 | `spk_sim >= 0.75` | `emo_neutral >= 0.70`<br>`ced_laughter < 0.10`<br>`ced_singing < 0.05`<br>`ced_screaming < 0.05` | `clipping_ratio == 0`<br>`2.5 <= CPS <= 9.0`<br>無重複幻覺字 |
| **T2** 自然表現級 | 帶輕微情緒的日常聊天 | `spk_sim >= 0.70` | `emo_neutral + emo_happy >= 0.65`<br>`ced_laughter < 0.25`<br>`ced_singing < 0.10`<br>`ced_screaming < 0.10` | `clipping_ratio < 0.001`<br>`2.0 <= CPS <= 10.0` |
| **T3** 邊界保留級 | 偏激動、明顯笑聲或收音稍偏，留作擴充或複檢 | `0.65 <= spk_sim < 0.70`（或落於 T2 外但未達尖叫／唱歌門檻） | 含 `ced_laughter >= 0.25`、嘆氣、或 `emo_other` 偏高但仍可辨識為正常說話 | 轉錄完整、無嚴重爆音 |

`spk_sim < 0.50`、ASR 空白／亂碼、或不符合任何一類者歸 `rejected`。重疊音與 < 1.5 秒的片段在 S2／S3 就已排除，不會進入分類。CAM++ 的 cosine 分布依模型版本而異，0.50／0.65／0.75 需依實際分布校正。

### 1.6 目錄結構

```text
D:\Rushia_new\data\audio\wav\雜談\     # 輸入（唯讀，只讀頂層 *.wav）

D:\TTSizer\
├── AI_models/                         # 模型權重
│   ├── pyannote/  silero_vad/  campplus/  ced/
│   ├── emotion2vec_plus_large/  qwen3_asr_1.7b_ja/
├── cache/                             # 中間產物，每份只存一次，可刪掉重建
│   ├── vod_index.jsonl                #   vod_id ↔ 原始檔（只追加）
│   ├── audio16k/<vod_id>.wav          #   唯一一份分析用長音檔（約 17 GB）
│   ├── diar/<vod_id>.rttm
│   ├── segments/<vod_id>.jsonl        #   片段索引（只有時間）
│   ├── scores/{acoustic,ced,emo,asr}/<vod_id>.jsonl
│   ├── scores/spk/<vod_id>.npy        #   CAM++ 原始 embedding（float16）
│   └── _state/<stage>/<vod_id>.done   #   完成標記（含參數＋模型雜湊）
└── output/
    ├── clips/<vod_id>/<clip_id>.wav   #   唯一一份實體切片（44.1 kHz mono PCM_16）
    ├── metadata/master_metadata.jsonl  target_speaker_centroid.npy
    ├── manifests/neutral_T1.list  neutral_T2.list  neutral_T3.list  screaming.list  singing.list
    ├── categorized/{neutral/T1,neutral/T2,neutral/T3,screaming,singing,rejected}/   # hardlink，每次重建
    ├── reports/                       #   統計、各階段 RTF、VRAM 峰值、抽聽清單
    └── logs/
```

**快取規則**：命中條件＝輸入指紋＋階段參數＋模型識別（名稱＋權重雜湊）都一致且 `.done` 存在；任一改變只讓該 VOD 的該階段及下游失效；寫入一律「先寫暫存檔再改名」。

### 1.7 `master_metadata.jsonl` 欄位

```json
{
  "clip_id": "v001_000042",
  "vod_id": "v001",
  "source_file": "【#潤羽るしあ初配信】みなさま、はじめまして！【新人Vtuber】 (2)_(Vocals).wav",
  "audio_path": "output/clips/v001/v001_000042.wav",
  "sample_rate": 44100,
  "start_sec": 1245.30,
  "end_sec": 1251.80,
  "duration": 6.50,
  "acoustic": { "rms_db": -18.4, "clipping_ratio": 0.0 },
  "speaker": {
    "model": "CAM++",
    "embedding_ref": "cache/scores/spk/v001.npy#42",
    "centroid_version": "c1",
    "cos_sim": 0.824
  },
  "audio_events": {
    "model": "CED-Base",
    "speech": 0.94, "singing": 0.01, "music": 0.02,
    "screaming": 0.00, "shout": 0.01, "laughter": 0.03
  },
  "emotion": {
    "model": "emotion2vec_plus_large",
    "top_label": "neutral",
    "scores": { "neutral": 0.86, "happy": 0.09, "angry": 0.01, "fearful": 0.00, "surprised": 0.02, "other": 0.02 }
  },
  "asr": {
    "model": "neosophie/Qwen3-ASR-1.7B-JA",
    "text": "今日はちょっとだけ配信して、そのあとApexやろうかなって思ってます。",
    "cps": 5.38
  },
  "classification": { "category": "neutral", "tier": "T1", "rules_version": "r1" }
}
```

`spk_sim < 0.50` 的片段沒有 `asr` 欄位（值為 `null`）。

### 1.8 GPU 並行策略（RTX 5060 Ti 16 GB）：先求穩，再量測調優

全部模型同時載入約 12–15 GB，但 Windows 桌面會佔 0.5–1 GB，batch 的 activation 也會變動，**不全部塞進同一程序**。策略分兩期，第一期跑通前不做任何效能優化。

**第一期：穩定基線（先跑通）**

* 階段依序執行、VOD 逐場處理，**不做任何跨階段或跨 VOD 的重疊**（S2／S3 也不重疊）。
* 保守參數：小 batch（S4 = 8、S5 = 4）、DataLoader `num_workers = 2`、S1 ffmpeg 4 程序；精度維持 §1.3（emotion2vec+ fp16、Qwen3-ASR bf16，其餘 fp32）。
* 每個階段結束卸載模型並 `torch.cuda.empty_cache()`。
* 所有可調參數都放在 `config.yaml` 的 `performance:` 區塊，程式內不寫死，第二期只改設定不改程式。
* 內建量測：每次執行都把各階段的牆鐘時間、RTF、處理速度（音訊小時／實際小時）、VRAM 峰值（`torch.cuda.max_memory_allocated`＋nvidia-smi）、GPU／CPU 平均使用率寫入 `output/reports/bench/<設定雜湊>.jsonl`（nvidia-smi 每秒取樣，以 subprocess 加 timeout 呼叫，不新增相依套件）。
* 通過條件：兩場測試場次端到端跑通（R4–R8），且同一設定連跑兩次結果相同。這份量測結果就是**基線**。

**第二期：參數調優（找最佳解）**

* 基準集固定為兩場測試場次；用 `scripts/bench.py` 依序套用候選設定、執行、彙整成比較表（`output/reports/bench/summary.md`）。
* **一次只改一個變數**，與基線比較；有效的改動疊加進新基線後再測下一項。候選項目依預估效益排序：

| 順序 | 參數 | 候選值 | 主要影響 |
| :--- | :--- | :--- | :--- |
| 1 | S5 ASR batch＋長度分桶 | batch 4／8／16／32；分桶開／關 | 最慢的階段 |
| 2 | S4 batch | 8／16／32／64 | GPU 使用率 |
| 3 | DataLoader `num_workers`／`prefetch_factor` | 2／4／6；2／4 | GPU 是否在等 I/O |
| 4 | S1 ffmpeg 程序數 | 4／6／8 | CPU、磁碟 I/O |
| 5 | CAM++／CED 執行後端 | ORT CUDA EP／ORT CPU EP | 小模型放 GPU 是否划算 |
| 6 | S2／S3 跨 VOD 重疊 | 關／開 | 填補 GPU 閒置 |
| 7 | S4 與 S5 兩程序跨 VOD 同時跑 | 關／開（合計約 11–12 GB） | 填補 GPU 閒置；兩個重模型會互搶運算單元，不會線性加速 |

* **最佳解的選法**：在所有候選中，選基準集**總牆鐘時間最短**、且同時符合以下條件者：
  1. VRAM 峰值 < 15 GB；
  2. 連跑 3 次沒有 OOM 或崩潰；
  3. 輸出與基線等價（判定標準見 R9）。
* 最佳設定寫回 `config.yaml` 的預設值，比較表與選擇理由記錄在 §5，然後才進行 59 場全量執行（R10）。

### 1.9 程式異動

| 項目 | 異動 |
| :--- | :--- |
| `ttsizer/main.py` | `STAGES` 換成 §1.4 七個階段；路徑改讀 `input_dir`／`models_dir`／`cache_dir`／`output_dir`；保留 `start_stage`／`end_stage`／`run_only_stage` |
| 新增 | `ttsizer/core/{register,standardize,diarize,segment,score,asr_ja,export_classify}.py`、`ttsizer/utils/{paths,cache,bench}.py`、`scripts/download_models.py`、`scripts/bench.py`、`tests/` |
| 移除 | `ttsizer/core/{audio_extract,vocals_extract,vocals_normalize,llm_diarize,ctc_align,outlier_detect,asr_process}.py`、`ttsizer/models/bs_roformer/`、`ttsizer/utils/vocal_utils.py`、`configs/config_kimmel_unwa_ft.yaml`、`configs/prompt_template.txt`、`requirements.txt`（因為不再做人聲分離，人聲分離相關程式碼也一起移除） |
| 設定 | `configs/config.yaml` 重寫；`.gitignore` 加 `AI_models/`、`cache/`、`output/`；`.env.example` 改為 `HF_TOKEN` |
| 文件 | README（安裝與執行改成 uv）、`ARCHITECTURE.md`、`docs/flows/`、`docs/guides/testing.md` |

不在範圍：人聲分離；TTS／SVC 訓練；英文轉片假名等文字正規化（匯出清單時只預留選項）；vLLM、TensorRT、`torch.compile`（Windows 不支援或需額外安裝）；雜談以外的資料夾。

## 2. 實作步驟

每步驗證通過才往下；每步結束跑 lint 全套。

**第一期：穩定基線**（全部使用 §1.8 的保守參數）

1. **P0 環境**：`.python-version`、`pyproject.toml`、`uv.lock`；刪 `requirements.txt`；`scripts/download_models.py`；`.gitignore`、`.env.example`。→ `uv sync`、R1、R2
2. **P1 S0–S1**：`register`、`standardize`、`utils/cache.py`、`utils/paths.py`、`utils/bench.py`（量測）、`main.py` 新 `STAGES`、`config.yaml` 的 `performance:` 區塊。→ V1、V2、R3
3. **P2 S2–S3**：`diarize`、`segment`。→ V3、V4、R4
4. **P3 S4＋S4a**：`score`、基準聲紋工具。→ R5、R6、H2
5. **P4 S5**：`asr_ja`。→ R7
6. **P5 S6**：`export_classify`、報告、抽聽清單。→ V5、R8、H1
7. **移除上游模組**（§1.9），清掉 unused import。→ V7
8. **基線確認**：兩場測試場次端到端連跑兩次，記錄基線量測。→ R8b

**第二期：調優與全量**

9. **P6 參數調優**：`scripts/bench.py`，依 §1.8 表格逐項量測、疊加，選出最佳解並寫回 `config.yaml`。→ R9
10. **全量執行** 59 場（使用最佳設定）。→ R10
11. **文件**：README、`ARCHITECTURE.md`、`docs/flows/`、`testing.md`；結案時把仍有效的決策（輸入不重做分離、hardlink、快取設計、全片段評分）寫成 ADR，同步索引。→ 人工檢查文件與程式一致

## 3. 驗收計畫

上游管線（影片輸入、Gemini、英文 ASR）無法在本資料上執行，所以沒有「改動前結果」可以逐行比對；真實環境驗收改以固定場次的實測數字為基準。

### 3.1 自動化（離線，不需 GPU）

| 項目 | 指令 | 通過標準 | 失敗時 |
| :--- | :--- | :--- | :--- |
| V1 `vod_id` 穩定 | `uv run pytest tests/test_register.py` | 登記 3 檔 → 新增 1 檔 → 重登記：原 3 檔 ID 不變、新檔拿下一號；檔案內容改變時指紋改變 | 修程式，不改已發的 ID |
| V2 快取命中與失效 | `uv run pytest tests/test_cache.py` | 同參數跑兩次：第二次 0 次處理；改參數：只有該階段與下游重跑；中斷模擬後不存在 `.done` | 修雜湊鍵或寫入流程 |
| V3 重疊區間扣除 | `uv run pytest tests/test_segment.py -k overlap` | 給定含重疊的 RTTM：輸出片段與重疊區間交集 0 秒；涵蓋重疊在片段頭、尾、中間、整段四種情況 | 修區間運算 |
| V4 片段長度 | `uv run pytest tests/test_segment.py -k duration` | 所有輸出片段 `1.5 <= duration <= 15.0`；> 15 秒的語音段會被切開而非丟棄 | 修切分邏輯 |
| V5 分類規則 | `uv run pytest tests/test_classify.py` | §1.5 每條門檻各取邊界兩側一筆（如 `spk_sim` 0.4999／0.50、`ced_singing` 0.2499／0.25），結果與規則表一致；優先順序 singing > screaming > neutral 有案例覆蓋 | 修程式；規則本身有疑義先問使用者 |
| V6 檢查會咬人 | 暫時把重疊扣除改成不扣、把 `spk_sim` 門檻比較改成 `>`，各跑一次後還原 | 破壞時 V3／V5 FAIL；還原後 PASS；`git diff` 不含暫時修改 | 測試寫錯，修測試 |
| V7 全套 | `uv run pytest`＋`uvx ruff@0.17.5 check .`＋`uvx --from ast-grep-cli@0.51.2 ast-grep test`＋`uvx --from ast-grep-cli@0.51.2 ast-grep scan`＋`bash D:/Rushia_on/scripts/lint.sh TTSizer` | 0 failed、0 違規 | 修到通過，不放寬設定 |

### 3.2 真實環境

測試場次固定為：單人雜談 1 場（`【#潤羽るしあ初配信】…`）＋連動 1 場（`【るしあ×かなた】アソビ大全でぼｋぼｋ！！…`）。

| 項目 | 操作 | 通過標準 | 失敗時 |
| :--- | :--- | :--- | :--- |
| R1 GPU | `uv run python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability())"` | 版本含 `cu128`、輸出 `(12, 0)`，小矩陣運算不報錯 | 修正 torch 來源設定 |
| R2 ORT CUDA EP | 以 CAM++ `.onnx` 跑假輸入並印出實際使用的 provider | 含 `CUDAExecutionProvider`、輸出 192 維 | CAM++／CED 改用 CPU EP，記錄在報告與 §5 |
| R3 輸入唯讀 | P1 前後列出輸入資料夾的檔名＋大小＋mtime 並比對 | 完全相同 | 立即停止，排查寫入點 |
| R4 S2–S3 | 對兩場測試場次執行 | 兩場都產生 RTTM 與片段索引；連動場重疊總秒數 > 0 且已切除；片段長度全在 1.5–15 秒 | 調 pyannote／VAD 參數，回報 |
| R5 S4 | 對兩場執行，記錄 `torch.cuda.max_memory_allocated`、nvidia-smi 峰值、RTF、`spk_sim < 0.50` 片段比例 | VRAM 峰值 < 15 GB；全部片段都有 CED／情緒／embedding；數字寫入 `output/reports/` | 降 batch |
| R6 免重跑 | 換一個基準聲紋（例如只用一半句子），重跑 S6 | 執行過程不初始化 CUDA（log 中沒有任何模型載入）；`cos_sim` 全部更新；`output/clips/` 檔案數不變 | 修 embedding 存取 |
| R7 ASR | 對兩場執行 | 所有 `spk_sim >= 0.50` 的片段都有 `asr.text`；空白／亂碼比例寫入報告；VRAM 峰值 < 15 GB | 檢查取樣率與批次設定 |
| R8 單一實體＋hardlink | 抽查 `output/categorized/` 中 5 個檔案的連結數與檔案 ID；連續跑兩次 S6 | 連結數 ≥ 2 且與 `output/clips/` 對應檔為同一檔案；第二次 S6 不新增 `clips/` 檔案、`categorized/` 內容相同 | 修匯出邏輯 |
| R8b 穩定基線 | 第一期保守參數下，對兩場測試場次清空 `cache/`、`output/` 後端到端連跑兩次 | 兩次都無錯誤跑完；兩次的 `master_metadata.jsonl` 分類完全相同、ASR 文字完全相同、各分數差異 ≤ 1e-3；`output/reports/bench/` 有完整基線量測 | 修到穩定才進第二期，不先做優化 |
| R9 參數調優（P6） | `uv run python scripts/bench.py`，依 §1.8 表格逐項量測 | ① 每個候選都有量測紀錄（牆鐘時間、處理速度、VRAM 峰值、GPU 使用率）② 選出的最佳解：VRAM 峰值 < 15 GB、連跑 3 次無 OOM／崩潰 ③ 與基線等價（使用者 2026-12-10 同意）：分類一致的片段 ≥ 99.5%、CED／情緒／`cos_sim` 分數最大差異 ≤ 0.02、ASR 文字完全相同的片段 ≥ 98% ④ 相對基線的加速倍率寫入 §5 | 不符合等價標準的候選直接淘汰；全部候選都不如基線就保留基線設定 |
| R10 全量執行 | 用 R9 選出的最佳設定，對 59 場執行完整管線 | 每場都有完成標記或在報告中列出失敗原因；報告列出各分類片段數與總時長；R3 再比對一次 | 依失敗原因修正後只重跑失敗場次 |

### 3.3 人工（使用者判斷，2026-12-10 同意採用以下建議值）

S6 自動從各類隨機抽 20 句產生抽聽清單（含 `clip_id`、分數、轉錄文字）。

| 項目 | 做法 | 通過標準 |
| :--- | :--- | :--- |
| H1 分類品質 | 從 T1、T2、T3、screaming、singing、rejected 各抽 20 句試聽 | **T1**：非本人 0 句、非平和（笑／叫／唱／爆音）≤ 1 句、轉錄明顯錯誤 ≤ 2 句<br>**T2**：非本人 0 句、應歸 screaming／singing ≤ 2 句<br>**T3**：非本人 ≤ 2 句<br>**screaming**：確實是尖叫／大叫／爆音 ≥ 16 句<br>**singing**：確實是唱歌／哼歌 ≥ 16 句<br>**rejected**：被誤丟的本人乾淨平和語音 ≤ 4 句<br>未達標：調 `config.yaml` 門檻、只重跑 S6、重新抽 20 句 |
| H2 基準聲紋 | 使用者從候選清單試聽並勾選 20–30 句 | 使用者確認 |

### 3.4 不在本次範圍

- 人聲分離品質（輸入已分離，不重做）。
- TTS／SVC 訓練效果。
- 雜談以外的資料夾。

## 4. 風險與假設

- **Blackwell 相容性**：onnxruntime-gpu 在 `sm_120` 上能否使用 CUDA EP 要靠 R2 實測；不行就讓 CAM++／CED 退回 CPU（模型小，影響有限）。Windows 上先 `import torch` 再建 ORT session，讓兩者共用 CUDA／cuDNN DLL。
- **torchaudio I/O**：新版 torchaudio 的讀檔 API 有變動，pyannote 一律用記憶體張量輸入。
- **相依衝突**：pyannote、FunASR、Qwen3-ASR 對 `transformers`／torch 版本的要求可能互相衝突，`uv lock` 失敗時回報衝突點再決定，不自行降級主要模型。
- **`neosophie/Qwen3-ASR-1.7B-JA`**：尚未實際下載確認模型與推論套件；P4 前先驗證。
- **門檻**：§1.5 的數值是初始值，CAM++ cosine 分布依模型版本而異，必須依第一批實測校正。
- **Windows**：multiprocessing 是 `spawn`，DataLoader worker 固定約 4 個、入口要有 `if __name__ == "__main__":`；所有產物用 ASCII ID 命名，避開 260 字元路徑上限與編碼問題。
- **VRAM 數字**都是估計值，以 R5、R7 實測為準。
- **調優的數值等價性**：改 batch 大小或執行後端時，fp16／bf16 的浮點誤差可能讓少數邊界片段換類別，或讓 ASR 批次生成的文字略有不同，因此 R9 用容許誤差判定，而不是要求逐位元相同。
- **基準集代表性**：只用兩場調出來的最佳設定，可能不適合歌回等片段特性不同的場次；R10 全量執行時會監看 VRAM 峰值，超出就退回較保守的 batch。
- **假設**：輸入的 `_(Vocals).wav` 人聲品質足夠，不需再分離（使用者 2026-12-10 確認）。

## 5. 實作結果

（2026-12-10，第一期＋P6；R10 全量尚未執行）

**第一期**：P1–P5 完成，V1–V7、R1–R8b 通過。實測重點（v008＋v014）：
- R4：v008 375 段、v014 751 段；重疊 ∩ 片段＝0；長度 1.5–14.94 秒。v008 因 <1.5 秒丟棄只保留約 56% 語音時間。
- R5：VRAM 峰值（smi，含桌面約 4 GB）6–7 GB；R6 換基準聲紋只重算 cos_sim、不 import torch；R7 742 句 0 空白 0 亂碼；R8 hardlink nlink＝2、重跑冪等；R8b 兩次乾淨重跑位元相同，總計約 1022–1063 秒（asr 約 500、score 約 260、diarize 約 201）。
- emotion2vec+ 對此主播幾乎不輸出 neutral（v008 emo_neutral ≥ 0.7 為 0／375，v014 為 5／751）。

**分類規則 r2**（使用者決定）：拿掉全部 emotion2vec+ 條件（T1／T2 的情緒門檻、screaming 的「激動情緒＋高 RMS」）。依據：r1 的 20 句 screaming 中 19 句只靠情緒條件成立，CED screaming 皆 < 0.02，文字為一般激動聊天。r2 分布：T1 243、T2 69、T3 73、screaming 1、singing 1、rejected 739。neutral 內 CED 最大值 screaming 0.068、shout 0.002、singing 0.033、laughter 0.015。
- 聲紋 < 0.50 的尖叫／唱歌不收（CED screaming ≥ 0.2 的 9 句中 8 句因聲紋 0.18–0.37 歸 rejected），使用者確認維持。
- 唱歌偵測在這兩場幾乎無樣本（singing ≥ 0.25 為 0 句），待全量後驗證。

**分類規則 r3**（依 81 句人工試聽，使用者授權微調）：
- neutral.ced_speech 0.60 → 0.38：v008 被 speech_low 拒絕的清楚語音 6 句（spk 0.76–0.84、CED speech 0.40–0.59），使用者判為應收 T1／T2；吸氣聲 v008_000175（0.36）仍拒絕。
- neutral.spk_min 0.65 → 0.68：v014 雙人聲 2 句（0.666、0.674）落在 T3；0.65–0.68 共 44 句，37 句來自 v014（pyannote 把多人併成 SPEAKER_10）。
- T1.cps_max 9.0 → 9.5：v008_000014（9.29）、v008_000220（9.14）使用者判為 T1。
- r3 分布：T1 294、T2 80、T3 32、screaming 1、singing 1、rejected 718。
- r4（使用者決定）：T1.cps_max 9.5 → 9.7。
- r5（依 r4 第二輪 107 句試聽）：spk_min 0.50 → 0.55，v014_000667（spk 0.501、CED screaming 0.38）尖叫者不是主播。第二輪錯誤率：T1 1／32、T2 2／13、T3 1／2、rejected 3／59。
- 未處理：v014（多人連動）雙人聲與主播單人句的 spk（0.59–0.74）、peak_db 都重疊，門檻分不開；待 H2 跨場次基準聲紋後重評。T1 中間夾笑聲（CED laughter 0.002）同樣抓不到。
- 未處理（現有特徵分不開）：T1 內的吸氣聲、小爆音、CED 沒抓到的笑聲（sigh、peak_db、laughter 在對錯兩組重疊）；T1／T2 的細分屬主觀判斷，樣本少不調。

**P6 調優**（`scripts/bench.py`，報告 `output/reports/bench/summary.md`）：
- 寫回：standardize_workers 8、score_batch_size 16、prefetch_factor 4、num_workers 2（S4 各組差異 ≤ 2%，屬雜訊等級）。
- ort_provider 維持 cuda（cpu 快 25%、分類 2／1126 改變，使用者選擇不混用後端）。
- asr_batch_size 改 8（使用者決定）：ASR 快 1.4 倍，轉錄與 batch 4 有 8% 不同（未達 ≥ 98% 門檻）；32 快 2.6 倍但 12% 不同、VRAM 15.3 GB。批次不進快取鍵，v008／v014 保留 batch 4 的轉錄。
- asr_length_bucketing 維持 false（轉錄 13% 不同）。

**試聽抽查**：`scripts/listen_ui.py`（H1 用），標記存 `output/reports/listening/review.jsonl`。
