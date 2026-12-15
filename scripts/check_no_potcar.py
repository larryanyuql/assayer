"""守卫：**绝不提交真实 POTCAR**（设计文档 §8.2、全局判据 5）。

VASP 许可证约束下 assayer 只维护**索引与哈希**，赝势正文永远留在用户自己的库里。
`.gitignore` 已经排除了 `POTCAR` / `POTCAR.*`（只放行 `POTCAR.spec`），
但"已经 `git add` 过"或"改名绕过"的情况 gitignore 拦不住——这个钩子补上那一层。

用法（pre-commit 会把待检查的文件路径作为命令行参数传进来）：

```powershell
python scripts/check_no_potcar.py <file> [<file> ...]
```

判定口径：

* 文件名是 ``POTCAR`` 或以 ``POTCAR.`` 开头（``POTCAR.spec`` 除外）→ 拒绝；
* 文件内容含赝势抬头特征（``PAW_PBE``/``PAW_LDA``/``PAW_PW91``/``USPP`` 后跟元素行
  且含 ``ENMAX``）→ 拒绝（防止有人把赝势改名成 ``data.txt`` 混进来）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

POTCAR_NAME = re.compile(r"^POTCAR(\.|$)")
ALLOWED_SUFFIXES = {".spec", ".json", ".md", ".yaml", ".yml", ".txt"}

#: 赝势正文的抬头特征：
#:   ① 第一行（非空）以家族名开头，形如 ``  PAW_PBE Si 05Jan2001``
#:   ② 随后若干行内出现真实的 ``ENMAX  =  245.345`` 赋值行
#:   两条同时满足才算"赝势正文"。只用其中一条会误伤源码/文档里提到这些词的注释
#:   （第一次实现就误报了 test_renderer.py 与 enmax_index.yaml）。
FAMILY_TOKENS = ("PAW_PBE", "PAW_LDA", "PAW_PW91", "USPP_LDA", "USPP_PW91", "PAW_GGA")
HEADER_LINE = re.compile(r"^\s*(" + "|".join(FAMILY_TOKENS) + r")\s+\S+", re.MULTILINE)
ENMAX_LINE = re.compile(r"^\s*ENMAX\s*=\s*\d", re.MULTILINE)
POTCAR_HEAD_BYTES = 4_000
MAX_SCAN_BYTES = 8_000


def looks_like_potcar(path: Path) -> str | None:
    """返回拒绝原因；通过检查返回 ``None``。"""
    name = path.name
    if POTCAR_NAME.match(name) and path.suffix not in ALLOWED_SUFFIXES:
        return f"文件名 {name!r} 是真实 POTCAR（只允许 POTCAR.spec 这类索引文件）"
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:MAX_SCAN_BYTES]
    except OSError:
        return None
    if HEADER_LINE.search(head[:POTCAR_HEAD_BYTES]) and ENMAX_LINE.search(head):
        return f"{path} 的内容像赝势正文（家族抬头 + ENMAX 赋值行），不得入库"
    return None


def main(argv: list[str]) -> int:
    problems: list[str] = []
    for argument in argv:
        path = Path(argument)
        if not path.is_file():
            continue
        reason = looks_like_potcar(path)
        if reason:
            problems.append(reason)
    if problems:
        print("禁止提交真实 POTCAR：", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(
            "只提交索引与哈希（tests/fixtures/potcar/POTCAR.spec）；"
            "真实赝势请放在平台配置的 POTCAR_ROOT 下。",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
