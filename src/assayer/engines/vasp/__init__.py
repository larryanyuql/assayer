"""assayer VASP 引擎适配器。

对外只暴露 :class:`~assayer.engines.vasp.adapter.VaspAdapter`；
``incar`` / ``poscar`` / ``kpoints`` / ``potcar`` / ``parser`` 是可独立测试的
纯模块（渲染是纯函数：``(配方步骤, 已解析参数, 材料几何) → {文件名: 内容}``，
设计文档 §3.3.2）。
"""

from __future__ import annotations

from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import INCAR_TAGS, render_incar
from assayer.engines.vasp.kpoints import densify_grid, render_kpoints
from assayer.engines.vasp.poscar import render_poscar
from assayer.engines.vasp.potcar import load_enmax_index, render_potcar

__all__ = [
    "INCAR_TAGS",
    "VaspAdapter",
    "densify_grid",
    "load_enmax_index",
    "render_incar",
    "render_kpoints",
    "render_poscar",
    "render_potcar",
]
