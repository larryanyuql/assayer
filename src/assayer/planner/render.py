"""渲染骨架的**兼容入口**——真源在 :mod:`assayer.models.render_doc`。

P5-01 起，渲染骨架由**引擎**生产（``EngineAdapter.build_render_document``），
planner 只负责把它塞进 ``PlanStep.extra["render_doc"]``：

* 结构定义（``RenderDocument``/``FileDocument``/``FileSection``/``SectionKind``）
  搬去 ``models/render_doc.py``——引擎不能 import ``planner/``，需要双方都能依赖的家；
* ``ENGINE_OUTPUT_FILES`` 与 ``render_document_for_step`` 的职责回到引擎里
  （VASP 的那份在 ``engines/vasp/adapter.py::VaspAdapter.build_render_document``）。

本模块保留只为不打断既有 import 路径（``assayer.planner`` 仍 re-export 这些名字）。
新代码请直接用 ``assayer.models.render_doc``。
"""

from __future__ import annotations

from assayer.models.render_doc import (
    RENDER_DOC_SCHEMA,
    FileDocument,
    FileSection,
    RenderDocument,
    SectionKind,
)

__all__ = [
    "RENDER_DOC_SCHEMA",
    "FileDocument",
    "FileSection",
    "RenderDocument",
    "SectionKind",
]
