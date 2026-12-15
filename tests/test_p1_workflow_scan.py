"""C-4（P1 缺陷批次）：材料目录扫描的后缀必须大小写不敏感、且补全结构后缀。

缺陷（代码审查 C-4 / T16）：``materials:`` 指向目录时用的是一张 glob 模式表
（``*.cif``/``*.CIF``/``*.vasp``/``*.poscar``/``*.POSCAR``/``POSCAR*``/``CONTCAR*``），
漏了 ``.VASP``/``.mcif``/``.contcar``。Windows 的 glob 不区分大小写、POSIX 区分，
所以同一份批次在两类机器上会**静默**算出不同的材料数。

修法（``cli/batch.py``）：目录扫描改成 ``path.suffix.lower()`` 判定 + ``POSCAR*``/
``CONTCAR*`` 命名前缀，后缀集合补 ``.mcif``/``.contcar``/``.vasp``（含大写变体）。

全部走 CLI（``batch expand --json`` / ``workflow plan``），断言"收得到结构文件、
不误收非结构文件"。
"""

from __future__ import annotations

import json
from pathlib import Path

from assayer.cli.main import app
from test_p1_workflow_support import (
    STRUCTURES,
    batch_file,
    copy_structure,
    load_report,
    plain_batch_file,
    plan_workflow,
    runner,
    simple_cif,
    workflow_file,
)

#: 目录里应当被扫到的结构文件（文件名 → 源夹具/内容）
STRUCTURE_FILES = {
    "a.VASP": ("Si2.POSCAR", None),
    "b.vasp": ("Al1.POSCAR", None),
    "c.mcif": (None, simple_cif("Ni", a=3.52, positions=[(0.0, 0.0, 0.0)])),
    "d.contcar": ("Co2.POSCAR", None),
    "e.McIf": (
        None,
        simple_cif(
            "V",
            a=3.00,
            positions=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        ),
    ),
    "POSCAR_extra": ("Si2x2x2.POSCAR", None),
    "CONTCAR_relaxed": ("Al4_cubic.POSCAR", None),
}

#: 目录里必须被**忽略**的非结构文件
NON_STRUCTURE_FILES = {
    "notes.txt": "这不是结构文件\n",
    "data.json": "{}\n",
    "x.cif.bak": "备份文件不该被扫到\n",
    "README.md": "# 说明\n",
}


def _material_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "structures"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (source, text) in STRUCTURE_FILES.items():
        if source is not None:
            copy_structure(source, directory / name)
        else:
            (directory / name).write_text(text or "", encoding="utf-8")
    for name, text in NON_STRUCTURE_FILES.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory


def _expand_names(batch: Path) -> tuple[int, dict]:
    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])
    payload = json.loads(result.output)
    return result.exit_code, payload


def test_directory_scan_accepts_all_suffixes_and_case_variants(tmp_path: Path) -> None:
    """.VASP/.vasp/.mcif/.McIf/.contcar + POSCAR*/CONTCAR* 命名都能被目录扫描收到。"""
    _material_directory(tmp_path)
    batch = plain_batch_file(tmp_path, materials=[{"path": "structures"}])

    code, payload = _expand_names(batch)

    assert code == 0, payload
    names = {Path(entry["source_path"]).name for entry in payload["entries"]}
    assert names == set(STRUCTURE_FILES), f"扫到的文件不对：{sorted(names)}"
    assert payload["failures"] == []
    # 非结构文件一个都不许混进来
    assert names.isdisjoint(NON_STRUCTURE_FILES)
    # 指纹去重不误伤：7 个文件是 7 条不同材料
    assert len(payload["entries"]) == len(STRUCTURE_FILES)
    assert {entry["formula"] for entry in payload["entries"]}


def test_directory_scan_does_not_take_non_structure_files(tmp_path: Path) -> None:
    """目录里只有非结构文件时：扫到 0 条（且不把它们当材料报错）。"""
    directory = tmp_path / "structures"
    directory.mkdir(parents=True)
    for name, text in NON_STRUCTURE_FILES.items():
        (directory / name).write_text(text, encoding="utf-8")
    batch = plain_batch_file(tmp_path, materials=[{"path": "structures"}])

    code, payload = _expand_names(batch)

    assert payload["entries"] == []
    assert payload["skipped"] == []
    assert code == 2, payload  # 空批次是用法错误（既有口径）


def test_single_file_paths_keep_working(tmp_path: Path) -> None:
    """显式单文件路径不回归：能读；不支持的后缀仍然明确报错（不静默）。"""
    _material_directory(tmp_path)
    good = plain_batch_file(
        tmp_path,
        materials=[
            {"path": "structures/a.VASP", "id": "si"},
            {"path": "structures/c.mcif", "id": "ni"},
        ],
        name="good.yaml",
    )
    code, payload = _expand_names(good)
    assert code == 0, payload
    assert {entry["entry_id"] for entry in payload["entries"]} == {"si", "ni"}

    bad = plain_batch_file(
        tmp_path,
        materials=[{"path": "structures/notes.txt", "id": "bad"}],
        name="bad.yaml",
    )
    code, payload = _expand_names(bad)
    assert code == 2, payload  # 0 条展开 = 空批次（既有口径：用法错误），但失败原因必须写明
    assert payload["entries"] == []
    assert payload["failures"] and "后缀不在支持范围" in payload["failures"][0]["detail"]


def test_workflow_plan_uses_the_same_directory_scan(tmp_path: Path, context) -> None:
    """工作流路径同样受益：``workflow plan`` 的批次条目数 = 目录里扫到的结构文件数。"""
    directory = tmp_path / "structures"
    directory.mkdir(parents=True, exist_ok=True)
    copy_structure("Si2.POSCAR", directory / "a.VASP")
    copy_structure("Al1.POSCAR", directory / "b.vasp")
    (directory / "c.mcif").write_text(
        simple_cif("Mg", a=3.20, positions=[(0.0, 0.0, 0.0)]), encoding="utf-8"
    )
    (directory / "d.contcar").write_text(
        (STRUCTURES / "Al4_cubic.POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (directory / "notes.txt").write_text("忽略我\n", encoding="utf-8")

    batch = batch_file(
        tmp_path,
        materials=[{"path": "structures"}],
        workflow=workflow_file(tmp_path),
    )
    report_path = tmp_path / "plan.json"
    result = plan_workflow(batch, report_path)

    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    sources = {Path(entry["source_path"]).name for entry in report["batch"]["entries"]}
    assert sources == {"a.VASP", "b.vasp", "c.mcif", "d.contcar"}
    assert len(report["stages"][0]["entries"]) == 4
