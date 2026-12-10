"""工具箱同步檔檢查：lint-sync.sha256 列出的檔案由個人工具箱同步，不得在專案內手動修改。

唯一來源：個人工具箱 global/lint/check_lint_sync.py；個人專案由 scripts/sync-lint.sh 同步成 repo 的 scripts/check_lint_sync.py。
在 repo 根目錄執行：python3 scripts/check_lint_sync.py（只用標準庫，CI 直接用 runner 的 python3）。
雜湊計算前去掉 \\r：Windows core.autocrlf 簽出成 CRLF 不算修改。
要改這些檔：改工具箱 global/lint 後重跑 sync-lint.sh；專案要自己客製時，刪掉清單中那一行，該檔就改由專案自己維護。
"""
import hashlib
import sys
from pathlib import Path

MANIFEST = Path("lint-sync.sha256")


def digest(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r", b"")).hexdigest()


def problems(entries: list[tuple[str, str]], read) -> list[str]:
    """entries：(雜湊, 路徑)；read(路徑) 回傳 bytes，檔案不存在時回傳 None。"""
    bad = []
    for expected, path in entries:
        data = read(path)
        if data is None:
            bad.append(f"{path}: 清單有列但檔案不存在")
        elif digest(data) != expected:
            bad.append(f"{path}: 內容和同步時不同（工具箱同步檔不得手動修改）")
    return bad


def parse(text: str) -> list[tuple[str, str]]:
    return [tuple(line.split(maxsplit=1)) for line in text.splitlines() if line.strip()]


def main() -> int:
    if not MANIFEST.is_file():
        print(f"{MANIFEST}: 不存在（先在個人工具箱執行 scripts/sync-lint.sh）")
        return 1

    def read(path: str):
        p = Path(path)
        return p.read_bytes() if p.is_file() else None

    bad = problems(parse(MANIFEST.read_text(encoding="utf-8")), read)
    for line in bad:
        print(line)
    if bad:
        print("改工具箱 global/lint 後重跑 sync-lint.sh；要改由專案自己維護，刪掉 lint-sync.sha256 中那一行。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
