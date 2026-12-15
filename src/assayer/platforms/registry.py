"""调度器注册表：``scheduler → 适配器类``（P5-02 的插件位）。

**为什么需要它**：P5-02 之前组合根 ``cli/context.py::AppContext.platform_adapter()``
写的是 ``if spec.scheduler == "slurm": return SlurmAdapter(...) else LocalAdapter(...)``，
提交路径里还各有一句 ``script_name = "job.slurm" if spec.scheduler == "slurm" else
"run.sh"``（``submit`` / ``resume`` / ``reconcile`` 三处）。那是硬编码的调度器分支：
加 PBS 得同时改四个文件，改漏一处就会把 ``job.pbs`` 当成 ``run.sh`` 上传，
远端 ``qsub`` 收到一个不存在的文件名——**看起来像"提交失败"，其实是组合根没跟上**。

现在组合根只说"按平台配置给我这个调度器"，**提交脚本名由适配器自己声明**
（:attr:`~assayer.platforms.base.PlatformAdapter.submit_script_name`）。
于是"新增调度器只落 ``platforms/``"（设计文档 §13）在**构造**这一环也成立。

``SCHEDULER_ADAPTERS`` 的键必须与 :data:`assayer.models.platform.Scheduler` 的
字面量一一对应（``tests/test_scheduler_registry.py`` 会逐个核对，漏一个就红）；
新增调度器 = 实现 :class:`~assayer.platforms.base.PlatformAdapter` + 在这里登记一行。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from assayer.platforms.base import PlatformAdapter
from assayer.platforms.local.adapter import LocalAdapter
from assayer.platforms.lsf.adapter import LsfAdapter
from assayer.platforms.pbs.adapter import PbsAdapter
from assayer.platforms.slurm.adapter import SlurmAdapter

if TYPE_CHECKING:  # pragma: no cover - 只为类型标注，运行期不导入
    from assayer.models.platform import PlatformSpec


class SchedulerNotAvailable(RuntimeError):
    """请求的调度器没有实现/没有登记（消息里必须列出现有调度器）。"""


#: 调度器名 → 适配器类（键与平台配置的 ``scheduler:`` 字段一致）
#:
#: 类型写成 ``type[LocalAdapter]`` 而不是 ``type[PlatformAdapter]``：四类适配器都
#: 继承 :class:`~assayer.platforms.local.adapter.LocalAdapter`，构造签名
#: ``(spec, *, name, transport)`` 由它定义——写抽象基类的话，mypy 会认为
#: ``__init__`` 只接受 ``spec``（抽象基类没有声明构造参数）。
SCHEDULER_ADAPTERS: dict[str, type[LocalAdapter]] = {
    "local": LocalAdapter,
    "slurm": SlurmAdapter,
    "pbs": PbsAdapter,
    "lsf": LsfAdapter,
}


def available_schedulers() -> list[str]:
    return sorted(SCHEDULER_ADAPTERS)


def create_adapter(spec: PlatformSpec, *, transport: Any = None) -> PlatformAdapter:
    """按平台配置构造适配器。未登记的调度器**报错并列出可选项**。

    ``transport`` 是测试注入点（假远端）；生产路径传 ``None``，由适配器惰性构造
    :func:`assayer.platforms.ssh.factory.make_transport`。
    """
    adapter_class = SCHEDULER_ADAPTERS.get(str(spec.scheduler))
    if adapter_class is None:
        raise SchedulerNotAvailable(
            f"调度器 {spec.scheduler!r} 尚未实现；已登记：{available_schedulers()}。"
            "要新增调度器：实现 assayer.platforms.base.PlatformAdapter，"
            "并在 platforms/registry.py 的 SCHEDULER_ADAPTERS 里登记一行"
        )
    return adapter_class(spec, name=spec.name, transport=transport)


__all__ = [
    "SCHEDULER_ADAPTERS",
    "SchedulerNotAvailable",
    "available_schedulers",
    "create_adapter",
]
