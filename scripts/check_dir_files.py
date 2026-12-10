"""資料夾程式檔數上限：版控中任一資料夾「直接底下」的程式檔超過 MAX_FILES 個即失敗。

取自 cmu_chat/scripts/check_dir_files.py，分類指引改成通用文字。只用標準庫。
只算直接子檔、不遞迴；副檔名同 check_file_lines.py；`__init__.py` 只是套件標記，不計。
唯一來源：個人工具箱 global/lint/check_dir_files.py。個人專案由 scripts/sync-lint.sh 同步成 repo 的 scripts/check_dir_files.py（勿直接改），
在 repo 根目錄執行：python3 scripts/check_dir_files.py；團隊專案由工具箱 scripts/lint.sh 執行。
"""
import subprocess
import sys
from collections import Counter
from pathlib import PurePosixPath

MAX_FILES = 10
EXTS = (".py", ".js", ".mjs", ".cjs", ".ts")
SKIP_NAMES = {"__init__.py"}
TEST_DIRS = {"test", "tests"}

GUIDE = {
    "程式": (
        "程式資料夾分類：同職責的小模組可依既有分層合併進既有模組（合併後仍 ≤ 800 行，可直接做）；"
        "要把檔案移進新的子套件／子資料夾會改 import 路徑與依賴契約，等同新增模組，"
        "先寫計劃書（`docs/plans/active/`，範本見 project-governance §3.2），使用者確認後再搬。"
        "不得為了過關把不同職責的程式硬塞進同一檔。"
    ),
    "測試": (
        "測試資料夾分類：不需計劃書，直接依被測模組或情境把測試檔分到子資料夾；測同一模組、內容很少的測試檔可以合併"
        "（合併後仍 ≤ 800 行）。搬移後同步更新 import、相對路徑，以及 `AGENTS.md`、ADR 索引、testing 指南裡的測試路徑。"
    ),
}


def is_test(folder: str) -> bool:
    return bool(TEST_DIRS.intersection(PurePosixPath(folder).parts))


def crowded(paths: list[str]) -> list[tuple[str, int]]:
    """paths：版控路徑。回傳直接子程式檔超過上限的資料夾，檔數多的在前；repo 根目錄記為 `.`。"""
    counts = Counter(
        str(PurePosixPath(path).parent) for path in paths
        if path.endswith(EXTS) and PurePosixPath(path).name not in SKIP_NAMES
    )
    bad = [(folder, n) for folder, n in counts.items() if n > MAX_FILES]
    return sorted(bad, key=lambda item: (-item[1], item[0]))


def report(bad: list[tuple[str, int]]) -> list[str]:
    lines = [f"{folder}/: {n} 個程式檔 > {MAX_FILES}" for folder, n in bad]
    for name in dict.fromkeys("測試" if is_test(folder) else "程式" for folder, _ in bad):
        lines.append(GUIDE[name])
    return lines


def main() -> int:
    # -z：非 ASCII 路徑不加引號跳脫
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, encoding="utf-8",
                           check=True, timeout=30).stdout.split("\0")
    bad = crowded([path for path in files if path])
    for line in report(bad):
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
