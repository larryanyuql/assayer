"""远端心跳文件 ``.assayer_status`` 的解析（**引擎无关**）。

这份文件是**提交脚本**写的（``KEY=VALUE`` 行），三源判定里的"退出码"一源就读它，
所以解析必须跨引擎共用一份：P5-01 之前它在 ``engines/vasp/parser.py`` 里，QE 若要
读心跳就得 import VASP（跨引擎依赖，语义上说不通），或者各自复制一份（迟早分叉）。

键名的历史包袱：``VASP_VERSION`` 是 P0 起的写法，脚本改叫 ``ENGINE_VERSION`` 会
让既有作业的心跳解析不出来，所以两个键都认，并且**都填到
``values["engine_version"]``**；``values["vasp_version"]`` 保留旧名供既有解析器读取。

注意：**当前提交脚本不写版本行**（``VERSION_KEYS`` 全仓无生产者），这一支只在解析
历史作业的心跳时命中；保留是为了不丢旧作业的版本证据，新脚本若写 ``ENGINE_VERSION``
会立即被识别（V-10 复核结论，2026-12-13）。
"""

from __future__ import annotations

from typing import Any

from assayer.engines.text import decode

#: ``<引擎>_VERSION`` 的全部已知写法
VERSION_KEYS = frozenset({"vasp_version", "qe_version", "engine_version"})

#: 心跳里的"退出码"写法（脚本写 ``EXIT_CODE``）
EXIT_CODE_KEYS = frozenset({"exit_code", "exitcode", "returncode"})

#: 心跳里承载**赝势内容哈希**的键（VASP 是 POTCAR_SHA256，QE 用 PSEUDO_SHA256）
PSEUDO_KEYS = frozenset({"potcar_sha256", "pseudo_sha256", "pseudopotential_sha256"})


def parse_assayer_status(text: str) -> dict[str, Any]:
    """解析远端自检文件 ``.assayer_status``（``KEY=VALUE`` 行）。

    返回的键一律小写（除 ``exit_code``/``engine_version`` 这类**规范化后的**键），
    未知键原样以小写形式保留——心跳是排障材料，解析器不该把没见过的键吞掉。
    """
    values: dict[str, Any] = {}
    for line in decode(text).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw = line.partition("=")
        key = key.strip().lower()
        raw = raw.strip()
        if key in EXIT_CODE_KEYS:
            try:
                values["exit_code"] = int(raw)
            except ValueError:
                values["exit_code"] = None
                values["exit_code_raw"] = raw
        elif key in VERSION_KEYS:
            values["engine_version"] = raw
            if key == "vasp_version":
                # 旧名保留：engines/vasp/parser.py 的既有路径读它
                values["vasp_version"] = raw
        elif key in PSEUDO_KEYS:
            values["pseudopotential_hash"] = raw
            if key == "potcar_sha256":
                values["potcar_sha256"] = raw
        elif key in {"host", "started_at", "finished_at"}:
            values[key] = raw
        else:
            values[key] = raw
    return values


__all__ = ["decode", "parse_assayer_status"]
