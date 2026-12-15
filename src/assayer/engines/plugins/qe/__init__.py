"""Quantum ESPRESSO（``pw.x``）引擎插件（P5-01）。

| 模块 | 职责 |
|---|---|
| :mod:`.adapter` | ``EngineAdapter`` 实现：参数解析（含 VASP 语义 → QE 变量名的翻译）、校验、渲染编排、三源判定 |
| :mod:`.input` | ``qe.in`` 的 namelist/卡片格式渲染（纯函数） |
| :mod:`.output` | ``pw.out`` 解析（能量/力/应力/收敛标记）与三源判定 |
| :mod:`.pseudos` | UPF 索引与哈希（与 POTCAR 同一套合规口径） |
| :mod:`.validators` | QE 特有的物理校验器（截断能、泛函↔赝势、占据方式） |
"""

from __future__ import annotations

from assayer.engines.plugins.qe.adapter import QEAdapter

__all__ = ["QEAdapter"]
