"""内容指纹与缓存键（设计文档 §3.6）。

**全局判据 4 的基础设施**：``step_cache_key`` 只由"科学输入"决定，因此
"同一输入必然复用、不同输入必然重算"是可断言的。

两种指纹的定位不同，别混用：

* :func:`step_cache_key`——**内容指纹**（生产缓存键）：同一科学输入恒定；
* :func:`plan_fingerprint`——**产出标识**：payload 含 ``request_id``，同一请求
  两次规划也不同，用来指认"这是一次计划产物/一次尝试"，不能当可复现凭据。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from assayer.models.material import MaterialSpec
from assayer.models.plan import ExecutionPlan, PlanStep


def step_cache_key(
    step: PlanStep,
    *,
    material_fingerprint: str,
    engine_version: str,
    material: MaterialSpec | None = None,
    fingerprint_parameters: Mapping[str, Any] | None = None,
) -> str:
    """单个作业的内容寻址键。

    公式（设计文档 §3.6）：材料指纹 + 配方 ``id@version`` + 引擎 + **参与缓存的
    科学输入视图**（配方 ``fingerprint_keys`` **∪ 用户显式覆盖的参数键**，见下）+
    引擎二进制版本。磁性/电荷态等**未进入参数**的科学输入通过
    ``material.content_fingerprint()`` 补进来，避免"改了磁序却命中缓存"。

    ``fingerprint_parameters`` 是引擎按"配方白名单 ∪ 用户显式覆盖"投影出的科学
    输入视图（见 :meth:`assayer.engines.base.EngineAdapter.fingerprint_view`）。
    **它就是 cache_key 的"参数"部分**：

    * 资源估算回灌的 ``cores_total``/``NCORE`` 这类运维参数不进白名单，所以换核数
      布局/平台不会让同一科学输入失效；
    * 用户通过 ``options``/``policy``/``--select`` **显式改过的参数必须进键**（即使
      不在配方白名单里，如 ``EDIFF``/``SIGMA``/``NSW``/``ISMEAR``）——否则会错误
      命中旧结果，比缓存失效更严重。键集合见 ``planner/plan.py`` 的
      ``Planner._fingerprint_parameters``。

    省略 ``fingerprint_parameters`` 时退回 ``step.resolved_parameters``（兼容未接线的
    调用方，行为等同旧版）。

    **schema 从 ``assayer.cachekey/1`` 升到 ``/2``**：参数口径从"全部已解析参数"
    改成"白名单 ∪ 用户显式覆盖的投影"，语义已变，旧键一律作废（否则新旧键可能相同
    而语义不同）。

    **这是唯一的缓存键生产实现**：模型层曾有一个 ``PlanStep.compute_content_hash``
    参考公式（schema ``/1``，缺 ``material_content``/``step_name``，零生产调用），
    已在 0.2.0 开发期删除——不要按旧公式自己算键，会与 CAS 永不命中。
    """
    payload: dict[str, Any] = {
        "schema": "assayer.cachekey/2",
        "material_fingerprint": material_fingerprint,
        "material_content": material.content_fingerprint() if material is not None else None,
        "recipe": f"{step.recipe_id}@{step.recipe_version}",
        "step_name": step.step_name,
        "engine": step.engine,
        "fingerprint_parameters": (
            dict(fingerprint_parameters)
            if fingerprint_parameters is not None
            else step.resolved_parameters
        ),
        "pseudopotential_hash": step.resolved_parameters.get("pseudopotential_hash", "unknown"),
        "engine_binary_version": engine_version,
    }
    return _sha256(payload)


def plan_fingerprint(plan: ExecutionPlan) -> str:
    """计划产物指纹（设计文档 §4 ``ExecutionPlan.fingerprint``）。

    payload 含 ``request_id``——它不传时由 ``uuid.uuid4`` 生成（批量/工作流
    则传 ``run_id``），所以本值是"**同一 ``request_id`` 下确定**"：标识一次
    计划产物/一次尝试，写进 run 记录、提交标记与恢复标记，供事后把产物对回
    计划。**同一请求规划两次，指纹必然不同**——这不是缺陷，而是"这是两次尝试"。

    纯内容指纹（同一科学输入 ⇒ 同一键）见 :func:`step_cache_key`。
    """
    payload = {
        "schema": "assayer.plan/1",
        "request_id": plan.request_id,
        "material_fingerprint": plan.material_fingerprint,
        "platform": plan.platform,
        "steps": [
            {
                "id": s.id,
                "stage": s.stage,
                "cache_key": s.cache_key,
                "outputs": sorted(s.outputs),
            }
            for s in plan.steps
        ],
    }
    return _sha256(payload)


def _sha256(payload: Any) -> str:
    text = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
