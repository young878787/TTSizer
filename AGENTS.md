# AGENTS.md

給在這個 repo 工作的 AI 程式助手：改程式前必讀的指示牌。人類使用者文件在 README.md。

## 專案與北極星

<一段話：這是什麼、主要流程>
**目標：<例如 快、準>。** 任何改動都要先問：<會不會讓 X 變差？>。衝突時 <誰優先>。

## 文件地圖

| 要找 | 看 |
|---|---|
| 模組職責、分層 | `ARCHITECTURE.md` |
| 完整流程、守門順序；圖的寫法 | `docs/flows/*.md`；規範 `docs/flows/README.md` |
| 為什麼這樣做；ADR 只記理由 | 先看索引 `docs/decisions/README.md`，再開 `docs/decisions/NNNN-*.md` |
| 守則全文（**現行規則以此為準**）、常見修改 | `docs/guides/coding-style.md` |
| 測試指令、分層節奏 | `docs/guides/testing.md` |
| Lint 設定與自訂規則、CI | `<設定檔清單>`、`.github/workflows/lint.yml` |
| 計畫：進行中 `docs/plans/active/`，結案 `docs/plans/completed/`（不刪） | 新計畫用 `YYYY-MM-DD-slug.md` |

修改或推翻決定時先問使用者，再新增一份 ADR、在舊 ADR 的狀態行補註「被 NNNN 修改／取代」，同一個 commit 更新索引與 coding-style。

## 常用指令

（L0 改什麼跑什麼、L1 單元＋流程、L2 全部、lint 全套，每行附說明）

## 紅線（細節見 coding-style.md，理由見 ADR；〔擋：…〕是違反時會擋下的檢查）

1. <規則一句話>。（NNNN）〔擋：`rule:<id>`、`test:<路徑>`〕
2. ...

## 不要碰

- <唯讀目錄、獨立 repo、不入版控的路徑、個人設定>

## 工作流程

- 簡單任務直接做；多檔案、架構、資料流、行為變更、效能、安全性先提計畫，等確認再做。不主動新增 .md 文件。
- 只改需求必要的部分，不順手重構，不新增 dependency；產品行為與驗收標準由使用者決定。
- 新增行為要新增測試；修 bug 先寫能重現的測試；已知問題用 `xfail(strict=True)` 並寫日期。
- commit 前 lint 全套必須 0 違規。不得為了過關放寬 lint 設定或自訂規則；確有必要的例外才加壓制註解，並寫原因。
- CI 沒跑的測試要寫清楚（CI 綠燈 ≠ 全部測試通過）。
- 回報分開寫「已實際執行確認」與「尚未驗證」。
- 改到流程（函式、順序、退回鏈、守門）的 commit 要同時更新 `docs/flows/`。
- 計畫結案時移到 `docs/plans/completed/`，把仍然有效的決策寫成 ADR，並同步 `ARCHITECTURE.md` 與 flows。
