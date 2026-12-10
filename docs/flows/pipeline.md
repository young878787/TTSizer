# 管線執行流程

入口：`uv run python -m ttsizer.main --config configs/config.yaml`。

## A. 編排與階段順序

階段：主程序；S2／S4／S5 使用 GPU，S4 另有 DataLoader worker 程序（Windows spawn），其餘為 CPU。

```mermaid
flowchart TD
    Main["main.main"] --> Active{"PipelineOrchestrator._active_stages<br/>run_only／start／end 合法？"}
    Active -- "否" --> Fail["❌ 結束碼 1"]
    Active -- "是" --> HasRegister{"register 在範圍內？"}
    HasRegister -- "是" --> Register["register.register<br/>更新 cache/vod_index.jsonl"]
    HasRegister -- "否" --> ReadIndex[("cache/vod_index.jsonl")]
    Register --> Select["register.active_vods<br/>來源存在＋vod_ids 篩選"]
    ReadIndex --> Select
    Select --> Loop["依 STAGES 執行 runner<br/>StageBench 量測"]
    Loop --> Ok{"階段例外？"}
    Ok -- "有" --> Halt["❌ 停止後續階段"]
    Ok -- "無" --> Done["✅ 全部完成"]
```

`STAGES`：register → standardize → diarize → segment → score → asr → export_classify。每個 runner 回傳本次實際處理的音訊秒數，量測寫入 `output/reports/bench/<performance 雜湊>.jsonl`。

## B. 單一階段的快取守門

階段：各階段 runner 內，逐 VOD。決策見計畫 §1.6 快取規則。

```mermaid
flowchart TD
    Upstream{"上游 .done 存在？"}
    Upstream -- "否" --> Missing["❌ RuntimeError：尚未完成上游"]
    Upstream -- "是" --> Key["cache.stage_key<br/>參數＋模型識別＋上游鍵"]
    Key --> Hit{"StageCache.is_done<br/>鍵相同且產物都在？"}
    Hit -- "是" --> Skip["⏭️ 略過"]
    Hit -- "否" --> Invalidate["StageCache.invalidate<br/>先刪舊 .done"]
    Invalidate --> Work["執行階段<br/>cache.atomic_output 寫暫存再改名"]
    Work --> Check{"產物齊全？"}
    Check -- "否" --> NoMark["❌ 不寫 .done"]
    Check -- "是" --> Mark["✅ StageCache.mark_done"]
```

S5（`asr_ja.run`）改以 clip_id 為單位：紀錄的 `key` 與目前鍵相同才沿用，`asr_ja.select_clips` 只挑達門檻且尚無有效紀錄的片段。

## C. 片段切分（S3）

階段：純函式（`segment.make_segments`），不做 IO。

```mermaid
flowchart TD
    Vad["segment.vad_speech<br/>max_speech_duration_s＝max_sec"] --> Blocks["segment.label_timeline<br/>重疊／單一語者區塊"]
    Blocks --> Split["segment.split_speech"]
    Split --> IsOverlap{"區塊為重疊？"}
    IsOverlap -- "是" --> Cut["❌ 切斷並丟棄重疊部分"]
    IsOverlap -- "否" --> SameSpk{"換成另一位語者？"}
    SameSpk -- "是" --> NewSeg["另起新片段"]
    SameSpk -- "否" --> Extend["延長目前片段<br/>無語者部分併入"]
    NewSeg --> Long["segment.split_long<br/>超過 max_sec 平均切開"]
    Extend --> Long
    Long --> Short{"長度 >= min_sec？"}
    Short -- "否" --> Drop["⏭️ 丟棄"]
    Short -- "是" --> Keep["✅ 寫入 cache/segments/vod_id.jsonl"]
```

`min_sec`＝1.5、`max_sec`＝15.0（`config.yaml` 的 `segment:`）。

## D. 分類規則（S6）

階段：純函式（`export_classify.classify`），門檻來自 `config.yaml` 的 `classify:`（`export_classify.DEFAULT_RULES`）。r2 起不使用 emotion2vec+ 分數（仍計算並寫入總表）。

```mermaid
flowchart TD
    Spk{"cos_sim >= spk_min？"}
    Spk -- "否" --> RejSpk["❌ rejected：spk_low"]
    Spk -- "是" --> Sing{"ced_singing 或 ced_music 達標？"}
    Sing -- "是" --> Singing["✅ singing"]
    Sing -- "否" --> Scream{"ced_screaming／ced_shout／爆音達標？"}
    Scream -- "是" --> Screaming["✅ screaming"]
    Scream -- "否" --> Gate{"ced_speech 與 neutral.spk_min 達標？"}
    Gate -- "否" --> RejGate["❌ rejected"]
    Gate -- "是" --> Asr{"export_classify.asr_problem<br/>空白／亂碼？"}
    Asr -- "是" --> RejAsr["❌ rejected：asr_*"]
    Asr -- "否" --> T1{"符合 T1 全部條件？"}
    T1 -- "是" --> TierOne["✅ neutral/T1"]
    T1 -- "否" --> T2{"符合 T2 全部條件？"}
    T2 -- "是" --> TierTwo["✅ neutral/T2"]
    T2 -- "否" --> TierThree["⚠️ neutral/T3"]
```
