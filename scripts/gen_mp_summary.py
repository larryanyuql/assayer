"""生成 ``assayer/tests/fixtures/materials_project/summary.json``（P4-01 的 MP 样本）。

**合成样本，不是真实 MP 导出**：字段形态照 Materials Project summary 导出的常见键
（``material_id`` / ``formula_pretty`` / ``structure`` / ``elements`` / ``nsites`` /
``is_metal`` / ``band_gap`` / ``chemsys`` / ``is_stable``），但 ID 用 ``mp-test-*``
以避免与真实条目混淆。结构取自仓库里已有的 VASP 结构夹具，保证与其它测试同源。

用法（在 ``assayer/`` 目录下）：

    .venv\\Scripts\\python.exe scripts\\gen_mp_summary.py

脚本是**可复跑**的：重新生成的字节与入库的 ``summary.json`` 一致（除 pymatgen
版本可能带来的浮点格式差异），所以样本本身入库、约 5.5 KB。
"""

from __future__ import annotations

import json
from pathlib import Path

from pymatgen.io.vasp import Poscar

ROOT = Path(__file__).resolve().parents[1]
STRUCTURES = ROOT / "tests" / "fixtures" / "structures"
TARGET = ROOT / "tests" / "fixtures" / "materials_project" / "summary.json"


def _structure(name: str) -> dict:
    return Poscar.from_file(str(STRUCTURES / name)).structure.as_dict()


def main() -> None:
    entries = [
        {
            "material_id": "mp-test-0001",
            "formula_pretty": "Si",
            "chemsys": "Si",
            "elements": ["Si"],
            "nsites": 2,
            "is_metal": False,
            "band_gap": 0.61,
            "is_stable": True,
            "theoretical": False,
            "structure": _structure("Si2.POSCAR"),
        },
        {
            "material_id": "mp-test-0002",
            "formula_pretty": "Al",
            "chemsys": "Al",
            "elements": ["Al"],
            "nsites": 1,
            "is_metal": True,
            "band_gap": 0.0,
            "is_stable": True,
            "theoretical": False,
            "structure": _structure("Al1.POSCAR"),
        },
        {
            "material_id": "mp-test-0003",
            "formula_pretty": "NiAl",
            "chemsys": "Al-Ni",
            "elements": ["Al", "Ni"],
            "nsites": 2,
            "is_metal": True,
            "band_gap": 0.0,
            "is_stable": True,
            "theoretical": False,
            "structure": _structure("NiAl1.POSCAR"),
        },
        {
            # 故意不带 structure：summary 导出里常见（只导了元数据），用于验证"跳过并记录原因"
            "material_id": "mp-test-0004",
            "formula_pretty": "Si",
            "chemsys": "Si",
            "elements": ["Si"],
            "nsites": 2,
            "is_metal": False,
            "band_gap": 1.2,
            "is_stable": False,
            "theoretical": True,
        },
        {
            "material_id": "mp-test-0005",
            "formula_pretty": "Fe",
            "chemsys": "Fe",
            "elements": ["Fe"],
            "nsites": 2,
            "is_metal": True,
            "band_gap": 0.0,
            "is_stable": True,
            "theoretical": False,
            "structure": _structure("Fe2.POSCAR"),
        },
    ]
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(
        json.dumps(
            {"schema": "materials-project/summary", "materials": entries},
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
