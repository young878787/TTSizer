# ADR 索引

ADR 只記「為什麼」。**現行規則看 `docs/guides/coding-style.md`、`docs/guides/testing.md` 與 lint**；要知道理由或要推翻規則時，先在這裡找到相關的 ADR 再打開。

- **被修改／取代**：後來修改或取代這份部分內容的 ADR。
- **強制方式**：違反時會擋下來的檢查（寫法見下）；`—` 表示只靠文字或人工。
- 新增 ADR、改狀態行時同步這張表；`<文件一致性測試>` 檢查一致性。

| 編號 | 標題 | 狀態 | 領域 | 被修改／取代 | 強制方式 |
|---|---|---|---|---|---|
| [0001](0001-docs-structure.md) | 文件結構 | 採用 | 文件 | — | — |

## 引用寫法

| 前綴 | 指的是 | 例 |
|---|---|---|
| `rule:` | ast-grep 規則 id（`rules/`） | `rule:subprocess-needs-timeout` |
| `eslint:` | ESLint 自訂規則名 | `eslint:no-window-show` |
| `contract:` | `.importlinter` 的契約 | `contract:C1` |
| `npm:` | `package.json` 的指令 | `npm:typecheck` |
| `test:` | repo 裡的測試檔或目錄 | `test:tests/unit/test_x.py` |
| `script:` | repo 裡的腳本 | `script:scripts/check_file_lines.py` |

統一寫法的好處是可以寫測試檢查「引用的東西真的存在」（第 7 節）。


## 規則

1. **只記理由**：背景、當時的實測、使用者的決定、取捨。寫成之後**內文不再修改**，只有狀態行可以補註。
2. 編號四位數、只增不重用；檔名 `NNNN-slug.md`（slug 小寫英數與 `-`）。
3. **改決定**（同一個 commit 做完）：
   - 先問使用者；
   - 新增一份 ADR 寫理由，狀態行寫「修改 [舊號] 第 N 條」或「取代 [舊號]」；
   - 舊 ADR 狀態行補註「第 N 條被 [新號] 修改／被 [新號] 取代」；
   - 更新 `docs/decisions/README.md` 索引；
   - 更新 coding-style／testing.md 的現行規則。
4. 放寬 lint 設定、自訂規則、依賴契約、行數上限，**等同改決策**，比照第 3 條。

## 範本

```markdown
# NNNN <標題>

- 狀態：採用（修改 [MMMM](MMMM-slug.md) 第 N 條）
- 日期：YYYY-MM-DD
- 來源：[計畫書](../plans/completed/YYYY-MM-DD-slug.md) §N；使用者 YYYY-MM-DD 的決定

## 背景

<為什麼需要決定；當時的實測數字>

## 決定

1. **<重點>**：<內容>
2. ...

## 後果

- <這個決定帶來的限制、還沒解決的問題、之後被哪份 ADR 處理（只能在狀態行補，內文寫成時就定了）>
```

狀態用：`採用`、`棄用`、`被 NNNN 取代`。

