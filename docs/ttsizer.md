# 基於 `taresh18/TTSizer` 的日文多人直播語音清洗與分類管線計畫

## 1. 專案目標與設計原則

本計畫針對**日文直播錄音（VOD）**（包含少量英文單字混說、多人連動／遊戲語音干擾、以及唱歌與尖叫等非背景雜訊人聲），以開源專案 **`taresh18/TTSizer`** 為核心骨架進行本機化改裝，達成以下目標：

1. **全本機自動化**：移除對外部商業 API（如 Gemini）的依賴，改用開源模型串接。
2. **精準剝離多人與異常發聲**：透過重疊音裁切與 `CAM++` 聲紋鎖定，確保單一目標主播的純淨度。
3. **一次處理、終身免重跑（Run Once, Reuse Forever）**：所有切分後的音檔皆保留於主池（Master Pool），並將所有模型的推論分數完整寫入 `metadata.jsonl`。未來無論要調整門檻、訓練平和底模、微調情緒模型或歌聲模型，只需透過腳本重篩 JSONL 並重建軟連結（Symlink），無需重跑任何 GPU 推論。
4. **明確分類歸檔**：將目標主播的聲音穩定劃分為 **`neutral`（含 T1–T3 分級）**、**`screaming`（尖叫／大叫）**、**`singing`（唱歌／清唱）** 三大類。

---

## 2. 核心技術棧與模型清單

| 管線階段 | 採用工具 / 模型 | 核心任務 | 備註 |
| :--- | :--- | :--- | :--- |
| **專案骨架** | `taresh18/TTSizer` | 階段化管理（`start_stage` / `end_stage`）、斷點續傳、音訊標準化 | 保留其模組化結構，替換核心推論節點 |
| **人聲分離** | `MelBandRoformer` | 剝離直播 BGM、遊戲音效、系統通知音 | TTSizer 原生支援，對遊戲雜訊效果最佳 |
| **語者分離 / 切分** | `Pyannote 3.1` + `Silero-VAD` | 標記多人時間軸、**硬刪重疊音（Overlap）**、切分為 3–15 秒片段 | 多人連動場景防雙重音色的關鍵 |
| **聲紋鎖定** | `CAM++`（3D-Speaker / ModelScope） | 計算每個片段與「目標主播基準聲紋」的餘弦相似度 | 同時過濾來賓、遊戲 NPC 與嚴重變聲 |
| **聲音事件偵測** | `CED`（AudioSet 527） | 精準偵測 `Singing`、`Music`、`Screaming`、`Shout`、`Laughter` | 彌補情緒模型對「溫柔清唱」的盲點，極輕量 |
| **語音情緒辨識** | `emotion2vec+ large` | 判斷 9 類情緒機率分布（`neutral`、`happy`、`angry`、`fearful` 等） | 區分平和聊天與高激發度大叫／笑鬧 |
| **日英混說 ASR** | `neosophie/Qwen3-ASR-1.7B-JA` | 日文為主、夾雜少量英文的高準度語音轉錄 | 取代預設 Whisper，提供更佳的日語口語與混說辨識 |

---

## 3. `taresh18/TTSizer` 改裝階段設計（Stage 0 – Stage 6）

為最大化 GPU 算力效率，管線採**由快到慢、先濾後轉**的漏斗順序執行：

### Stage 0：前置準備 — 建立目標主播基準聲紋（僅需做一次）
* 從目標主播的直播中，人工挑選 **20–30 句最標準、最平和的乾淨聊天片段**（總長約 2–3 分鐘）。
* 使用 **`CAM++`** 提取這批音檔的 Embedding 並取平均值，存為 `target_speaker_centroid.npy`。
* 同時統計這批標準語音的基礎聲學基準（如日常基頻中位數 $F_0$、平均音量 RMS），供後續物理規則參考。

### Stage 1：音訊標準化與人聲分離（沿用 TTSizer）
* 將原始直播 VOD 轉為統一格式（建議 `44.1kHz` 或 `24kHz`，Mono，WAV）。
* 執行 TTSizer 內建的 **`MelBandRoformer`** 剝離背景音樂與遊戲音效，輸出純人聲長音檔。

### Stage 2：多人時間軸標記、重疊音硬裁切與 VAD 細切
* 使用 **`Pyannote 3.1`** 產出整場直播的語者時間軸（RTTM）。
* **重疊音防禦（關鍵改裝）**：撰寫腳本掃描 RTTM，凡是同一時間點出現 $\ge 2$ 位語者（無論是否包含目標主播），**直接將該重疊區間標記為無效並切除**，絕不使用語音分離模型硬拆兩人聲（避免金屬偽影汙染 TTS）。
* 對剩餘的單人區間執行 **`Silero-VAD`**，切分為 **3 秒至 15 秒**的短片段，統一存入 `master_clips/` 並賦予唯一 ID（如 `vod001_000123.wav`）。

### Stage 3：`CAM++` 聲紋鎖定與物理硬規則初篩
* **物理指標計算（純 CPU，極快）**：
  * 計算波形削波比例（`clipping_ratio`，觸及 $\pm 0.98$ 的樣本佔比），抓出大叫爆麥。
  * 計算片段 RMS 音量與信噪比估計。
* **`CAM++` 聲紋比對**：
  * 計算每個片段與 `target_speaker_centroid.npy` 的 Cosine Similarity（`spk_sim`）。
  * **篩選策略**：
    * `spk_sim < 0.50`：高機率為來賓、遊戲角色或純雜訊，直接標記為 `other_speaker` 並跳過後續 ASR 與情緒推論，省下大量算力。
    * `0.50 <= spk_sim < 0.65`：可能是主播本人的**唱歌（共鳴改變）或尖叫（聲帶失真）**，保留進入 Stage 4 進一步判定。
    * `spk_sim >= 0.65`：高機率為目標主播正常說話聲線。

### Stage 4：聲音事件與情緒雙模型標註
對通過 Stage 3（`spk_sim >= 0.50`）的片段並行跑兩個模型，並將完整機率寫入 Metadata：
1. **`CED` (AudioSet 527)**：記錄 `ced_speech`、`ced_singing`、`ced_music`、`ced_screaming`、`ced_shout`、`ced_laughter` 機率。
2. **`emotion2vec+ large`**：記錄最高機率標籤 `emo_label` 以及 `emo_neutral`、`emo_happy`、`emo_angry`、`emo_fearful`、`emo_surprised`、`emo_other` 等完整分數。

### Stage 5：日英混說 ASR 轉錄（`neosophie/Qwen3-ASR-1.7B-JA`）
* 對目標主播片段（包含 `neutral` 與備用的 `screaming` / `singing` 片段，若算力有限可優先跑 `neutral`）執行 **`neosophie/Qwen3-ASR-1.7B-JA`** 進行轉錄。
* **日英混說與字速驗證**：
  * 計算語速 **CPS（Characters Per Second）**：過低（如 $< 2.0$ 字/秒）常為拖長音唱歌或發呆；過高或出現大量重複字元常為尖叫破音導致的 ASR 幻覺。
  * 記錄文字長度、是否含英文單字比例，不對英文混說做強制剔除，保留原始轉錄文本供後續 TTS 前端（G2P）決定是否轉片假名。

### Stage 6：自動化分類與 `neutral` (T1–T3) 軟連結歸檔
* 根據下節的規則引擎，讀取 `metadata.jsonl` 並為每筆資料打上 `category` 與 `tier` 標籤。
* 在輸出目錄建立**軟連結（Symlink）**指向 `master_clips/` 中的原始切片，同時匯出各分類專屬的訓練清單（`.list` / `.jsonl`）。

---

## 4. 三大主分類與 `neutral` (T1–T3) 分級標準

以下門檻為初始建議值，實作時可先抽樣 100 句人工聽檢微調（因不重跑模型，調整門檻只需 1 秒重新歸檔）：

### A. 三大主分類判定優先順序

1. **`singing`（唱歌 / 清唱 / 哼歌）**
   * **條件**：`spk_sim >= 0.50` **且**（`ced_singing >= 0.25` **或** `ced_music >= 0.35`）。
   * **用途**：未來若想訓練歌聲轉換（SVC）或歌聲合成（SVS）模型可直接取用。

2. **`screaming`（尖叫 / 大叫 / 高激發爆音）**
   * **條件**：非 `singing`，`spk_sim >= 0.50` **且** 符合以下任一項：
     * `ced_screaming >= 0.20` 或 `ced_shout >= 0.25`
     * `clipping_ratio >= 0.005`（明顯爆麥）
     * `emo_label` 為 `angry` / `fearful` / `surprised` 且機率 `>= 0.70`（伴隨高 RMS 音量）
   * **用途**：隔離於正常訓練集之外；未來若做戲劇化情緒 TTS 可作為極端情緒樣本。

3. **`neutral`（平和聊天與一般對話）**
   * **條件**：排除上述 `singing` 與 `screaming`，且 `ced_speech >= 0.60`、`spk_sim >= 0.65`。
   * 進一步細分為 **T1、T2、T3** 三個等級：

### B. `neutral` 內部分級標準（T1 – T3）

| 等級 | 定位與訓練用途 | 聲紋相似度 (`CAM++`) | 情緒與事件 (`emotion2vec+` / `CED`) | 聲學與 ASR 條件 |
| :--- | :--- | :--- | :--- | :--- |
| **`T1`（黃金底模級）** | **純平和聊天**。訓練 TTS 底模 / 第一階段 LoRA 首選，確保發音最穩、不飄音。 | `spk_sim >= 0.75` | `emo_neutral >= 0.70`<br>`ced_laughter < 0.10`<br>`ced_singing < 0.05`<br>`ced_screaming < 0.05` | `clipping_ratio == 0`<br>字速正常（`2.5 <= CPS <= 9.0`）<br>無重複幻覺字 |
| **`T2`（自然表現級）** | **帶輕微情緒的日常聊天**（微微笑意、語氣較生動）。適合第二階段微調自然對話感。 | `spk_sim >= 0.70` | `emo_neutral + emo_happy >= 0.65`<br>`ced_laughter < 0.25`<br>`ced_singing < 0.10`<br>`ced_screaming < 0.10` | `clipping_ratio < 0.001`<br>字速正常（`2.0 <= CPS <= 10.0`） |
| **`T3`（邊界保留級）** | **偏激動、帶明顯笑聲或收音稍偏的對話**。不建議直接混入底模，留作擴充或人工複檢。 | `0.65 <= spk_sim < 0.70`（或分數落於 T2 之外但未達尖叫/唱歌門檻） | 含輕微 `ced_laughter >= 0.25`、嘆氣、或 `emo_other` 偏高但仍可辨識為正常說話 | 轉錄文字完整、無嚴重爆音 |

*(註：凡是 `spk_sim < 0.50`、重疊音、`dur < 1.5s` 或 ASR 輸出空白／亂碼者，統一歸入 `rejected/`。)*

---

## 5. 目錄結構與「免重跑」Metadata 設計

### 建議目錄結構
```text
dataset_workspace/
├── 00_raw_vods/                  # 原始直播檔案 (.mp4 / .wav / .mkv)
├── 01_vocals_separated/          # MelBandRoformer 輸出的純人聲長檔
├── 02_master_clips/              # 所有切分後的單人切片 (實體檔案只存這裡一份)
│   └── vod001/
│       ├── vod001_000001.wav
│       └── vod001_000002.wav
├── 03_metadata/
│   ├── target_speaker_centroid.npy
│   ├── master_metadata.jsonl     # 核心總表：包含所有模型原始分數與 ASR 文字
│   └── manifests/                # 直接供 TTS 訓練讀取的清單
│       ├── neutral_T1.list
│       ├── neutral_T2.list
│       ├── neutral_T3.list
│       ├── screaming.list
│       └── singing.list
└── 04_categorized_symlinks/      # 透過腳本自動建立的軟連結資料夾（不佔雙倍硬碟空間）
    ├── neutral/
    │   ├── T1/
    │   ├── T2/
    │   └── T3/
    ├── screaming/
    ├── singing/
    └── rejected/
```

### `master_metadata.jsonl` 欄位範本（免重跑核心）
每一行代表一個音檔切片，完整保存所有模型輸出：

```json
{
  "clip_id": "vod001_000042",
  "audio_path": "02_master_clips/vod001/vod001_000042.wav",
  "source_vod": "vod001",
  "start_sec": 1245.30,
  "end_sec": 1251.80,
  "duration": 6.50,
  "has_overlap": false,
  "acoustic": {
    "rms_db": -18.4,
    "clipping_ratio": 0.0
  },
  "speaker": {
    "model": "CAM++",
    "cos_sim": 0.824
  },
  "audio_events": {
    "model": "CED-Base",
    "speech": 0.94,
    "singing": 0.01,
    "music": 0.02,
    "screaming": 0.00,
    "shout": 0.01,
    "laughter": 0.03
  },
  "emotion": {
    "model": "emotion2vec_plus_large",
    "top_label": "neutral",
    "scores": {
      "neutral": 0.86,
      "happy": 0.09,
      "angry": 0.01,
      "fearful": 0.00,
      "surprised": 0.02,
      "other": 0.02
    }
  },
  "asr": {
    "model": "neosophie/Qwen3-ASR-1.7B-JA",
    "text": "今日はちょっとだけ配信して、そのあとApexやろうかなって思ってます。",
    "cps": 5.38
  },
  "classification": {
    "category": "neutral",
    "tier": "T1"
  }
}
```

---

## 6. 實作與除錯注意事項

1. **顯存管理（VRAM）與分階段釋放**：
   * `MelBandRoformer`、`Pyannote 3.1`、`emotion2vec+ large` 與 `Qwen3-ASR-1.7B-JA` 若同時常駐 GPU 會佔用大量 VRAM。務必善用 `taresh18/TTSizer` 的分階段設計，**每跑完一個 Stage 就卸載模型並執行 `torch.cuda.empty_cache()`**，讓 12GB–24GB 顯卡也能穩定批次處理數十小時的直播檔。
2. **`neosophie/Qwen3-ASR-1.7B-JA` 的日英混說處理**：
   * 若發現轉錄出的英文單字（如遊戲名稱、縮寫）在後續 TTS 訓練時容易發音怪異，建議在匯出 `.list` 清單的階段再做文字正規化（例如統一轉片假名或保留原樣），**不要覆寫 `master_metadata.jsonl` 裡的原始轉錄文字**。
3. **快速驗證門檻（抽檢法）**：
   * 第一場直播跑完 Stage 5 後，先寫一個小腳本從 `neutral/T1`、`T2`、`T3`、`screaming`、`singing` 各隨機抽 20 句試聽。只要微調 Stage 6 的門檻參數重跑分類腳本，即可在幾秒內完成精準校準。