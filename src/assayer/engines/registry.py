"""引擎注册表：``name → 适配器工厂``（P5-01 的插件位）。

**为什么需要它**：P5-01 之前的组合根 ``cli/context.py::AppContext.engine()`` 是
这样写的——"如果引擎不是 vasp 就报错"，并且直接 ``VaspAdapter(potcar_root=…,
hubbard_u_table=…)``。那是硬编码的引擎分支：加一个引擎就得改 cli（组合根）的代码。

现在组合根只说"按平台配置给我这个引擎"，**构造细节属于引擎自己**：每个工厂从
:class:`~assayer.models.platform.PlatformSpec` 里取它需要的那部分（VASP 要
``POTCAR_ROOT`` 与 U 表，QE 要 ``PSEUDO_ROOT`` 与截断能余量）。于是
"新增引擎只落 ``engines/``"（设计文档 §13）在**构造**这一环也成立。

``ENGINE_FACTORIES`` 的键与配方 ``engines:`` 段的键、平台 ``env.executables``
的逻辑名一致；新增引擎 = 实现 :class:`~assayer.engines.base.EngineAdapter` +
在这里登记一行。

工厂的第二个参数 ``config`` 是**组合根从合并后的配置层解析出的引擎构造参数**
（见 :func:`create_engine`）：只有用户/项目层真正覆盖过的配置键才会出现，未覆盖时
传 ``None``。这样"用户改了配置却没生效"不会再发生在引擎构造这一环。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from assayer.engines.base import EngineAdapter
from assayer.engines.plugins.qe.adapter import QEAdapter
from assayer.engines.vasp.adapter import VaspAdapter

if TYPE_CHECKING:  # pragma: no cover - 只为类型标注，运行期不导入
    from assayer.models.platform import PlatformSpec


class EngineNotAvailable(RuntimeError):
    """请求的引擎没有实现/没有登记（消息里必须列出现有引擎）。"""


def _make_vasp(spec: PlatformSpec, config: Mapping[str, Any] | None = None) -> EngineAdapter:
    """按平台 + 配置层构造 VASP 适配器。

    ``config`` 里当前只认 ``enmax_index_path``（来自 ``pseudopotential.enmax_index``，
    权威 ENMAX 索引）：未覆盖时 ``None`` → 适配器用包内 ``config/enmax_index.yaml``，
    与接线前行为一致（E-1/E-3 的"生成了权威索引却没有消费入口"由此闭环）。
    """
    settings = dict(config or {})
    return VaspAdapter(
        potcar_root=spec.env.potcar_root,
        enmax_index_path=settings.get("enmax_index_path"),
        require_local_potcar=False,
        executable=spec.env.executables.get("vasp", "vasp_std"),
        kpoint_density_target=spec.preferences.kpoint_density,
        # +U 的 U 值来自平台/课题组配置，**不在代码里**（全局判据 1）
        hubbard_u_table=spec.preferences.hubbard_u_table,
    )


def _make_qe(spec: PlatformSpec, config: Mapping[str, Any] | None = None) -> EngineAdapter:
    """按平台 + 配置层构造 QE 适配器。

    配置层目前没有 QE 需要的构造参数（赝势索引走平台 ``preferences.extra``）；
    ``config`` 参数只为与 :data:`ENGINE_FACTORIES` 的统一签名对齐——``create_engine``
    因此不必按引擎分叉，新增引擎也不会被"少一个参数"卡住。
    """
    return QEAdapter(
        pseudo_root=spec.env.pseudo_root,
        pseudo_index_path=spec.preferences.extra.get("qe_pseudo_index"),
        ecutwfc_factor=float(spec.preferences.extra.get("ecutwfc_factor") or 1.2),
        ecutwfc_min=float(spec.preferences.extra.get("ecutwfc_min") or 40.0),
        ecutrho_ratio=float(spec.preferences.extra.get("ecutrho_ratio") or 8.0),
        kpoint_density_target=spec.preferences.kpoint_density,
        hubbard_u_table=spec.preferences.hubbard_u_table,
    )


#: 引擎名 → 工厂（键与配方 ``engines:`` 段一致）。
#: 工厂签名统一为 ``(PlatformSpec, Mapping[str, Any] | None) -> EngineAdapter``。
ENGINE_FACTORIES: dict[str, Callable[[PlatformSpec, Mapping[str, Any] | None], EngineAdapter]] = {
    "vasp": _make_vasp,
    "qe": _make_qe,
}


def available_engines() -> list[str]:
    return sorted(ENGINE_FACTORIES)


def create_engine(
    name: str,
    spec: PlatformSpec,
    *,
    engine_config: Mapping[str, Any] | None = None,
) -> EngineAdapter:
    """按平台配置 + 配置层里的引擎构造参数构造引擎适配器。

    ``engine_config`` 由组合根（``cli/context.py``）从**合并后的配置层**解析后传入：
    只有用户/项目层真正覆盖过的配置键才会出现（例如
    ``pseudopotential.enmax_index`` → ``{"enmax_index_path": ...}``）。未覆盖时传
    ``None``，引擎继续用包内默认值——**行为与接线前完全一致**。

    未登记的引擎**报错并列出可选项**。
    """
    factory = ENGINE_FACTORIES.get(name)
    if factory is None:
        raise EngineNotAvailable(
            f"引擎 {name!r} 尚未实现；已登记：{available_engines()}。"
            "要新增引擎：实现 assayer.engines.base.EngineAdapter，"
            "并在 engines/registry.py 的 ENGINE_FACTORIES 里登记一行"
        )
    return factory(spec, engine_config)


__all__ = ["ENGINE_FACTORIES", "EngineNotAvailable", "available_engines", "create_engine"]
