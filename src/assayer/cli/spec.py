"""作业来源（``SPEC``）的解析与产物定位——派生分析类命令共用的一层。

**为什么单独一个模块**：凡是"拿若干已收敛作业做相减/派生"的命令（``stability``、
``elastic``，以后还有 ``phonon``），第一件事都是回答同一个问题——这个 ``SPEC``
指向哪一次计算、它的产物躺在哪个目录。这个答案只有一份：

* ``run:<id>[@step]`` → 本地运行目录 ``<runs>/<run_id>`` + **作业目录名**
  （``step_dir_name``）+ ``outputs/``；
* ``dir:<path>`` → 就是那个目录（离线/归档数据）；
* ``<浮点数>`` → 只有化学势位置允许（没有结构可谈）。

写两遍就会漂（P3-02 就踩过 ``fetch`` 与 ``stability`` 各写一套目录规则的坑：
作业目录名不是步骤名，而是 ``step.id`` 的净化形式）。所以**唯一实现**在
``assayer.platforms.base.step_dir_name``（生成远端作业脚本的那一侧是它的主要消费者）；
本模块只 re-export 给命令用，不再保留第二份（两份实现曾长期并存且注释互相指向）。
命令只消费。

**注意**：本模块不做物理判断，也不读结果库里的能量口径——它只负责"东西在哪"。
"这个数能不能用"由各命令自己按口径核对（见 ``analysis/stability.py`` 与
``analysis/elastic.py`` 的说明）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # pragma: no cover - 仅类型
    from assayer.cli.context import AppContext

#: 作业目录名的**唯一实现**在平台层（见 :func:`assayer.platforms.base.step_dir_name`）。
#: 这里只 re-export：CLI 命令定位 ``<run>/<作业目录>/outputs`` 与远端脚本生成必须
#: 用同一套净化规则，两份实现会漂（本模块曾有第二份，注释还指向 ``fetch.py``）。
from assayer.platforms.base import step_dir_name as step_dir_name

SpecKind = Literal["run", "dir", "dataset", "value"]


class SpecError(ValueError):
    """``SPEC`` 写法不对，或它指向的作业不满足"可派生"的前提。"""


@dataclass(frozen=True)
class Spec:
    """一个计算来源（run / 目录 / 纯数值）。"""

    raw: str
    kind: SpecKind
    value: float | None = None
    run_id: str | None = None
    step: str | None = None
    path: Path | None = None


def parse_spec(raw: str) -> Spec:
    """把命令行里的 ``SPEC`` 变成结构化来源。

    纯数值只允许出现在"化学势"位置（``--mu``）：那里要的就是 eV/原子，
    没有结构可谈。其余位置给纯数值会被明确拒绝，因为成分未知就算不出 Δn/面积。
    """
    text = str(raw).strip()
    if not text:
        raise SpecError("SPEC 不能为空")
    if text.startswith("run:"):
        body = text[len("run:") :]
        run_id, _, step = body.partition("@")
        run_id = run_id.strip()
        if not run_id:
            raise SpecError(f"SPEC {raw!r} 缺少 run id（写成 run:<run_id>[@<step>]）")
        return Spec(raw=text, kind="run", run_id=run_id, step=step.strip() or None)
    if text.startswith("dir:"):
        path = Path(text[len("dir:") :]).expanduser()
        if not path.is_dir():
            raise SpecError(f"SPEC {raw!r} 指向的目录不存在或不是目录：{path}")
        return Spec(raw=text, kind="dir", path=path)
    if text.startswith("dataset:"):
        # 数据集：一个目录里装多次计算的产物（声子需要"参考 + 若干位移"多份 OUTCAR）。
        # 与 ``dir:`` 的区别是语义——``dir:`` 是"一个作业的产物目录"，
        # ``dataset:`` 是"一组作业的集合"，由具体命令定义内部布局。
        path = Path(text[len("dataset:") :]).expanduser()
        if not path.is_dir():
            raise SpecError(f"SPEC {raw!r} 指向的数据集目录不存在：{path}")
        return Spec(raw=text, kind="dataset", path=path)
    try:
        return Spec(raw=text, kind="value", value=float(text))
    except ValueError:
        pass
    # 裸 run id（字母数字/点/下划线/短横）也接受：命令行里少打 4 个字符
    if all(char.isalnum() or char in "-_." for char in text):
        return Spec(raw=text, kind="run", run_id=text)
    raise SpecError(f"无法解析 SPEC {raw!r}：请写成 run:<run_id>[@<step>] / dir:<path> / <浮点数>")


#: 静态步的名字前缀（``static``、``static_charged``、``scf`` 都算）
_STATIC_HINTS = ("static", "scf")


def is_static_step(step_name: str) -> bool:
    """静态/非自洽步：``static``、``static_charged``、``scf`` 都算。

    用**前缀**匹配而不是精确相等：各配方的静态步名字不同（带电缺陷叫
    ``static_charged``），精确匹配会让"多步作业"全部要求用户手写 ``@step``。
    """
    return any(step_name == hint or step_name.startswith(hint) for hint in _STATIC_HINTS)


def pick_result(results: list[Any], spec: Spec, label: str) -> Any:
    """从一次 run 的多个收敛结果里挑出"要用的那个结果"。

    规则（宁可报错也不猜）：

    1. 显式 ``@step`` 后缀 → 只认它；
    2. 只有一个结果 → 就是它；
    3. 有且仅有一个 ``static``（或 DOS/能带的 ``scf``）步 → 用它；
    4. 其余情况列出候选，要求用户指定。
    """
    if not results:
        raise SpecError(f"{label}：结果库里没有该 run 的收敛结果（先 `assayer fetch`）")
    if spec.step:
        wanted = spec.step
        matched = [
            item
            for item in results
            if item.step_id == wanted or item.step_id.rsplit(":", 1)[-1] == wanted
        ]
        if len(matched) != 1:
            raise SpecError(
                f"{label}：@{wanted} 匹配到 {len(matched)} 个结果"
                f"（候选：{[item.step_id for item in results]}）"
            )
        return matched[0]
    if len(results) == 1:
        return results[0]
    statics = [item for item in results if is_static_step(item.step_id.rsplit(":", 1)[-1])]
    if len(statics) == 1:
        return statics[0]
    raise SpecError(
        f"{label}：该 run 有 {len(results)} 个收敛结果，无法自动判断用哪一个"
        f"（候选：{[item.step_id for item in results]}）；请写成 run:{spec.run_id}@<step>"
    )


def structure_from_outputs(
    outputs_dir: Path, *, prefer: tuple[str, ...] = ("CONTCAR", "POSCAR")
) -> Any | None:
    """读结构产物。静默跳过 pymatgen 的 POTCAR 检查。

    ``prefer`` 的顺序很重要：**默认 ``CONTCAR`` 优先**（弛豫后的结构才是"结果"），
    但弹性（``IBRION=6``）必须反过来——那类作业的 ``CONTCAR`` 是**最后一个形变胞**
    （实测：4 原子 fcc Al 的弹性步 CONTCAR 是 P4mm 四方），拿它判晶系会把立方
    体系当成四方，进而用错整套 Born 判据。所以那里传 ``("POSCAR", "CONTCAR")``。
    """
    from pymatgen.io.vasp import Poscar

    for name in prefer:
        path = outputs_dir / name
        if path.is_file() and path.stat().st_size > 0:
            return Poscar.from_file(
                str(path), check_for_potcar=False, read_velocities=False
            ).structure
    return None


def composition_of(structure: Any) -> dict[str, float]:
    """结构 → ``{元素: 原子数}``（整胞口径）。"""
    counts: dict[str, float] = {}
    for site in structure:  # pymatgen Structure
        symbol = str(site.specie)
        counts[symbol] = counts.get(symbol, 0.0) + 1.0
    return counts


def read_text(path: Path) -> str:
    """读文本产物（缺失或不可读 ⇒ 空串：调用方自己决定这是不是致命的）。"""
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def resolve_outputs(context: AppContext, spec: Spec, label: str) -> Path:
    """把一个 ``SPEC`` 解析成"装着产物的目录"。

    ``run:`` 走结果库确定**用哪一步**（``@step`` 或唯一的静态步），再拼目录；
    ``dir:`` 直接返回。``value`` 型在这里没有意义（缺结构），明确拒绝。
    """
    if spec.kind == "value":
        raise SpecError(f"{label or spec.raw}：不允许直接给一个数 {spec.value}——这里要结构/产物")
    if spec.kind in ("dir", "dataset"):
        assert spec.path is not None
        return spec.path
    assert spec.run_id is not None
    record = context.store.load_run(spec.run_id)
    if record is None:
        raise SpecError(f"{label or spec.raw}：找不到运行 {spec.run_id}")
    picked = pick_result(context.store.list_results(spec.run_id), spec, label or spec.raw)
    run_dir = Path(record.local_dir) if record.local_dir else context.runs(spec.run_id)
    outputs_dir = run_dir / step_dir_name(picked.step_id) / "outputs"
    if not outputs_dir.is_dir():
        raise SpecError(
            f"{label or spec.raw}：找不到 {outputs_dir}；先 `assayer fetch {spec.run_id}`"
        )
    return outputs_dir
