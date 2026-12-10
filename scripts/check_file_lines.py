"""程式檔行數上限（project-governance §6.7）：版控中的程式檔（含測試）超過 MAX_LINES 行即失敗。

取自 cmu_chat/scripts/check_file_lines.py，拆分指引改成通用文字。只用標準庫。
唯一來源：個人工具箱 global/lint/check_file_lines.py。個人專案由 scripts/sync-lint.sh 同步成 repo 的 scripts/check_file_lines.py（勿直接改），
在 repo 根目錄執行：python3 scripts/check_file_lines.py；團隊專案由工具箱 scripts/lint.sh 執行。
"""
import subprocess
import sys
from pathlib import PurePosixPath

MAX_LINES = 800
EXTS = (".py", ".js", ".mjs", ".cjs", ".ts")
TEST_DIRS = {"test", "tests"}

GUIDE = {
    "程式": (
        "程式拆分：依既有分層與模組職責，把程式搬到既有模組（可直接做）；依賴只往下，不製造環狀 import。"
        "需要新增模組檔才拆得開時，先寫計劃書（`docs/plans/active/`，範本見 project-governance §3.2），"
        "說明新模組歸哪一層、名稱與搬移內容，使用者確認後再拆。"
    ),
    "測試": (
        "測試檔拆分：不需計劃書，直接依被測模組或情境拆成多個測試檔，放在原檔所在的測試資料夾並沿用命名；"
        "共用 helper 與 fixture 放既有的共用檔。被 `AGENTS.md` 紅線或 ADR 索引引用的測試檔保留原檔名，或同步更新引用。"
    ),
}


def is_test(path: str) -> bool:
    return bool(TEST_DIRS.intersection(PurePosixPath(path).parts[:-1]))


def over_limit(counts: dict[str, int]) -> list[tuple[str, int]]:
    """counts：版控路徑 → 行數。回傳超標的程式檔，行數多的在前。"""
    bad = [(path, n) for path, n in counts.items() if path.endswith(EXTS) and n > MAX_LINES]
    return sorted(bad, key=lambda item: -item[1])


def report(bad: list[tuple[str, int]]) -> list[str]:
    lines = [f"{path}: {n} 行 > {MAX_LINES}" for path, n in bad]
    for name in dict.fromkeys("測試" if is_test(path) else "程式" for path, _ in bad):
        lines.append(GUIDE[name])
    return lines


def main() -> int:
    # -z：非 ASCII 路徑不加引號跳脫
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, encoding="utf-8",
                           check=True, timeout=30).stdout.split("\0")
    counts = {}
    for path in filter(None, files):
        if path.endswith(EXTS):
            with open(path, encoding="utf-8") as f:
                counts[path] = sum(1 for _ in f)
    bad = over_limit(counts)
    for line in report(bad):
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
