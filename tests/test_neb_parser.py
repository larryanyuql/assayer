"""VASP 原生 NEB 的输入渲染与输出解析（P3-08）。

夹具是**真跑**出来的原生 NEB 目录（探针：H₂ 拉伸、``IMAGES=2``、``np=2``），
切成"INCAR 头 + NEB 块 + 最后一个离子步 + 收尾块"。这里钉的是几条实测机制：

* 镜像目录名是两位数字，**端点没有 OUTCAR**（VASP 不算固定端点）；
* 能量只在各镜像自己的 OUTCAR 里（顶层没有 OUTCAR）；
* ``energy of chain is (eV)`` 在经典 NEB 里**恒为 0**（``chain_force`` 显式重置），
  所以能量不能从那一行读；
* 力的来源是 ``TOTAL-FORCE (eV/Angst)`` 块——``IBRION=3`` 不印 ``FORCES: max atom``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from assayer.engines.vasp.incar import INCAR_TAGS
from assayer.engines.vasp.neb import (
    NebFormatError,
    image_directories,
    image_geometries,
    image_geometry_from_poscar,
    incar_text,
    parse_image_outcar,
    parse_incar_tags,
    poscar_text,
    read_neb_directory,
    read_neb_incar,
    write_neb_inputs,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "catalysis"
NEB_H2 = FIXTURES / "neb_h2"


# --------------------------------------------------------------------------- INCAR


def test_images_and_spring_are_whitelisted_native_tags():
    """IMAGES/SPRING 是**原生** VASP 标签（chain.F），不是 VTST 扩展——必须planner 能写。"""
    assert "IMAGES" in INCAR_TAGS
    assert "SPRING" in INCAR_TAGS
    assert INCAR_TAGS["IMAGES"].max_value == 99  # 目录名两位数字
    # LCLIMB 是 VTST 的爬坡像，这份二进制里没有它——白名单里就不该有
    assert "LCLIMB" not in INCAR_TAGS


def test_incar_text_renders_known_tags_in_table_order():
    text = incar_text({"IMAGES": 3, "SPRING": -5, "IBRION": 3, "POTIM": 0.2})
    assert " IMAGES = 3" in text
    assert " SPRING = -5" in text
    assert text.index("IBRION") < text.index("IMAGES") < text.index("SPRING")


def test_incar_text_rejects_unknown_tag():
    with pytest.raises(Exception):
        incar_text({"IMGAES": 3})


def test_parse_incar_tags_ignores_comments():
    tags = parse_incar_tags("# 注释\n IMAGES = 2 ! 行内注释\nSPRING=-5\n")
    assert tags == {"IMAGES": "2", "SPRING": "-5"}


def test_read_neb_incar_keeps_only_relevant_keys(tmp_path):
    (tmp_path / "INCAR").write_text(
        "IMAGES = 4\nSPRING = -5\nPOTIM = 0.1\nFOO = 1\n", encoding="utf-8"
    )
    tags = read_neb_incar(tmp_path)
    assert tags == {"IMAGES": "4", "SPRING": "-5", "POTIM": "0.1"}


# --------------------------------------------------------------------------- POSCAR


def test_poscar_text_groups_species_and_keeps_order():
    """元素必须按首次出现分组；同元素内部顺序不变（NEB 靠逐原子对应插值）。"""
    text = poscar_text(
        title="probe",
        lattice=np.diag([5.0, 5.0, 5.0]),
        symbols=["Al", "O", "Al"],
        fractional=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]),
    )
    lines = text.splitlines()
    assert lines[0] == "probe"
    assert lines[5].split() == ["Al", "O"]
    assert lines[6].split() == ["2", "1"]
    # 第一个 Al 是原来的第 0 个，第二个 Al 是原来的第 2 个
    assert lines[8].split()[:3] == [
        "0.0000000000000000",
        "0.0000000000000000",
        "0.0000000000000000",
    ]
    assert lines[9].split()[:3] == [
        "0.2500000000000000",
        "0.2500000000000000",
        "0.2500000000000000",
    ]


def test_poscar_text_writes_selective_flags():
    text = poscar_text(
        title="probe",
        lattice=np.diag([5.0, 5.0, 5.0]),
        symbols=["Al", "Al"],
        fractional=np.zeros((2, 3)),
        selective=[[False, False, False], [True, True, True]],
    )
    assert "Selective dynamics" in text
    body = text.split("Direct", 1)[1].splitlines()
    rows = [line for line in body if line.strip()]
    assert rows[0].split()[3:6] == ["F", "F", "F"]
    assert rows[1].split()[3:6] == ["T", "T", "T"]


def test_poscar_text_rejects_shape_mismatch():
    with pytest.raises(NebFormatError):
        poscar_text(
            title="x",
            lattice=np.diag([5.0, 5.0, 5.0]),
            symbols=["Al", "Al"],
            fractional=np.zeros((3, 3)),
        )


# --------------------------------------------------------------------------- 输出解析


def test_parse_image_outcar_reads_energy_tangent_and_neighbours():
    text = (NEB_H2 / "01" / "OUTCAR").read_text(encoding="utf-8", errors="replace")
    data = parse_image_outcar(text)
    assert data["energy"] == pytest.approx(-6.68082959, abs=1e-6)
    assert data["tangent_force"] is not None
    assert data["left_distance"] == pytest.approx(0.084898, abs=1e-5)
    assert data["right_distance"] == pytest.approx(0.105328, abs=1e-5)
    assert data["max_force"] is not None and data["max_force"] > 0.0


def test_parse_image_outcar_refuses_unfinished_outcar():
    """半成品 OUTCAR（缺收尾块）不能用：最后那个能量是"跑到一半"的值。"""
    text = (NEB_H2 / "01" / "OUTCAR").read_text(encoding="utf-8", errors="replace")
    truncated = text.replace("General timing and accounting", "STEP WAS KILLED")
    with pytest.raises(NebFormatError):
        parse_image_outcar(truncated)


def test_parse_image_outcar_refuses_missing_energy():
    with pytest.raises(NebFormatError):
        parse_image_outcar("General timing and accounting\n", require_complete=True)


def test_chain_energy_line_is_zero_for_real_neb():
    """``energy of chain is (eV)`` 在 SPRING≤0 时恒为 0——所以镜像能量只能从 TOTEN 读。

    这一条钉的是"读错行"的后果：把 0 当成镜像能量会让整条路径变成一条零线。
    """
    text = (NEB_H2 / "02" / "OUTCAR").read_text(encoding="utf-8", errors="replace")
    chain_lines = [line for line in text.splitlines() if "energy of chain is" in line]
    assert chain_lines, "夹具里应当有 NEB 的能量行"
    assert all("0.000000" in line for line in chain_lines)
    data = parse_image_outcar(text)
    assert abs(float(data["energy"])) > 1.0  # 真能量不是 0


def test_image_directories_are_two_digit_and_sorted():
    directories = image_directories(NEB_H2)
    assert [index for index, _ in directories] == [0, 1, 2, 3]


def test_read_neb_directory_accepts_endpoints_without_outcar():
    """端点只有 POSCAR（VASP 不算固定端点是正常的），不该被当成"缺文件"。"""
    outputs, problems = read_neb_directory(NEB_H2)
    assert problems == []
    assert [output.index for output in outputs] == [1, 2]
    assert all(output.tangent_force is not None for output in outputs)


def test_read_neb_directory_flags_missing_interior_image(tmp_path):
    import shutil

    for name in ("INCAR", "KPOINTS", "00", "01", "02", "03"):
        source = NEB_H2 / name
        target = tmp_path / name
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
    (tmp_path / "01" / "OUTCAR").unlink()
    outputs, problems = read_neb_directory(tmp_path)
    assert any("01" in item and "OUTCAR" in item for item in problems)
    assert [output.index for output in outputs] == [2]


def test_read_neb_directory_needs_three_directories(tmp_path):
    (tmp_path / "00").mkdir()
    (tmp_path / "01").mkdir()
    with pytest.raises(NebFormatError):
        read_neb_directory(tmp_path)


def test_image_geometries_prefers_contcar_and_checks_species_order():
    positions, symbols, lattice, indices = image_geometries(NEB_H2)
    assert indices == [0, 1, 2, 3]
    assert symbols == ["H", "H"]
    assert lattice.shape == (3, 3)
    # CONTCAR 存在时用的是它（与 POSCAR 不同）
    assert not np.allclose(positions[1], positions[2])


def test_image_geometry_from_poscar_of_adsorbate():
    _lattice, symbols, fractional = image_geometry_from_poscar(
        FIXTURES / "adsorption" / "al111_o_fcc" / "POSCAR"
    )
    assert symbols.count("Al") == 16
    assert symbols.count("O") == 1
    assert fractional.shape == (17, 3)


# --------------------------------------------------------------------------- 写输入


def _geometry(index: int) -> dict[str, object]:
    return {
        "title": f"image {index:02d}",
        "lattice": np.diag([5.0, 5.0, 5.0]),
        "symbols": ["H", "H"],
        "fractional": np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5 + 0.07 * (index + 1)]]),
    }


def test_write_neb_inputs_creates_top_level_and_image_directories(tmp_path):
    written = write_neb_inputs(
        tmp_path,
        tags={"IMAGES": 2, "SPRING": -5, "IBRION": 3},
        kpoints="k\n0\nGamma\n1 1 1\n0 0 0\n",
        images=[_geometry(index) for index in range(4)],
        potcar="POTCAR-TEXT\n",
    )
    names = {path.relative_to(tmp_path).as_posix() for path in written}
    assert names == {
        "INCAR",
        "KPOINTS",
        "POTCAR",
        "00/POSCAR",
        "01/POSCAR",
        "02/POSCAR",
        "03/POSCAR",
    }
    assert (tmp_path / "INCAR").read_text(encoding="utf-8").count("IMAGES") == 1


def test_write_neb_inputs_rejects_image_count_mismatch(tmp_path):
    """``IMAGES=2`` 要 4 个几何；少给一个的话 VASP 会静默少读一个镜像（实测过）。"""
    with pytest.raises(NebFormatError):
        write_neb_inputs(
            tmp_path,
            tags={"IMAGES": 3},
            kpoints="k\n0\nGamma\n1 1 1\n0 0 0\n",
            images=[_geometry(index) for index in range(4)],
        )


def test_write_neb_inputs_requires_images_tag(tmp_path):
    with pytest.raises(NebFormatError):
        write_neb_inputs(
            tmp_path,
            tags={"SPRING": -5},
            kpoints="k\n0\nGamma\n1 1 1\n0 0 0\n",
            images=[_geometry(index) for index in range(3)],
        )
