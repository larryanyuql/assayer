"""渲染骨架的中立家园（``RenderDocument``/``FileDocument``/``FileSection``）。

**为什么从 ``planner/render.py`` 搬到这里**（P5-01）：骨架的**生产者**从 planner
变成了引擎——planner 只把引擎交回来的文档塞进 ``PlanStep.extra["render_doc"]``。
而 ``engines/`` 不得 import ``planner/``（设计文档 §2.1），引擎要构造同样的结构就
必须有一个双方都能依赖的家。``models/`` 是地基，符合"新数据模型落 models/"的既有
设计决定。

骨架仍然是**普通 dict**（可 JSON 序列化），这些类只是构造成本很低的辅助：
``PlanStep`` 依旧是 engines 与 platforms 之间唯一的交接对象。
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from assayer.models.material import MaterialSpec

#: render_doc 的 schema 版本（引擎可据此拒绝不认识的结构）
RENDER_DOC_SCHEMA = "assayer.render_doc/1"


class SectionKind(str, Enum):
    """一个文件里的截面类型。引擎按 kind 决定怎么写。

    前四个是 P0 起就有的 VASP 四件套；``CONTROL``…``K_POINTS`` 是 P5-01 为
    QE 的 namelist/卡片补的——它们是"输入文件的组成块"这一层抽象，不绑定任何引擎。
    """

    INCAR = "incar"
    KPOINTS = "kpoints"
    POSCAR = "poscar"
    POTCAR = "potcar"
    README = "readme"
    #: QE 的 ``&CONTROL`` 段
    CONTROL = "control"
    #: QE 的 ``&SYSTEM`` 段
    SYSTEM = "system"
    #: QE 的 ``&ELECTRONS`` 段
    ELECTRONS = "electrons"
    #: QE 的 ``&IONS`` 段
    IONS = "ions"
    #: QE 的 ``&CELL`` 段
    CELL = "cell"
    #: QE 的 ``ATOMIC_SPECIES`` 卡片
    ATOMIC_SPECIES = "atomic_species"
    #: QE 的 ``CELL_PARAMETERS`` 卡片
    CELL_PARAMETERS = "cell_parameters"
    #: QE 的 ``ATOMIC_POSITIONS`` 卡片
    ATOMIC_POSITIONS = "atomic_positions"
    #: QE 的 ``K_POINTS`` 卡片
    K_POINTS = "k_points"
    #: QE 的赝势（UPF）声明，与 VASP 的 POTCAR 段同位不同物
    PSEUDO = "pseudo"


class FileSection(dict):
    """一个截面：``{"kind": <SectionKind 值>, "payload": {...}}``。

    用 ``dict`` 子类而不是 pydantic 模型，是因为它要**原样**存进
    ``PlanStep.extra`` 并参与 ``model_dump_json``；多余的模型层只会带来
    序列化往返的坑，没有收益。
    """

    def __init__(self, kind: SectionKind | str, payload: dict[str, Any]) -> None:
        super().__init__(
            kind=kind.value if isinstance(kind, SectionKind) else str(kind), payload=payload
        )

    @property
    def kind(self) -> str:
        return str(self["kind"])

    @property
    def payload(self) -> dict[str, Any]:
        return dict(self["payload"])


class FileDocument(dict):
    """一个待渲染文件：名字 + 若干截面。"""

    def __init__(self, filename: str, sections: list[FileSection]) -> None:
        super().__init__(filename=filename, sections=list(sections))

    def section(self, kind: SectionKind | str) -> dict[str, Any] | None:
        wanted = kind.value if isinstance(kind, SectionKind) else str(kind)
        for item in self["sections"]:
            if item["kind"] == wanted:
                return dict(item["payload"])
        return None


class RenderDocument(dict):
    """一次渲染请求：引擎 + 材料 + 参数 + 文件清单。"""

    def __init__(
        self,
        *,
        engine: str,
        step_name: str,
        parameters: dict[str, Any],
        material: MaterialSpec,
        files: list[FileDocument],
    ) -> None:
        super().__init__(
            schema=RENDER_DOC_SCHEMA,
            engine=engine,
            step_name=step_name,
            parameters=parameters,
            material=material,
            files=list(files),
        )

    @property
    def files(self) -> dict[str, FileDocument]:
        return {doc["filename"]: doc for doc in self["files"]}

    def file(self, filename: str) -> FileDocument:
        try:
            return self.files[filename]
        except KeyError as exc:
            raise KeyError(f"渲染文档里没有 {filename}；现有：{sorted(self.files)}") from exc


__all__ = [
    "RENDER_DOC_SCHEMA",
    "FileDocument",
    "FileSection",
    "RenderDocument",
    "SectionKind",
]
