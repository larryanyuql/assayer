"""VASP 的**产物契约**：哪些文件能判定、要拉回、能当缓存产物。

P5-01 之前这四张表是 ``cli/commands/{status,fetch}.py`` 里的模块常量
（``DEFAULT_FILES`` / ``STEP_OUTPUT_FILES`` / ``REQUIRED_FILES`` /
``CACHE_PRODUCTS``）。它们是**引擎事实**（"能带步会多出 EIGENVAL"只对 VASP
成立），放在 cli 里就等于"加一个引擎必须改 cli"。搬到 ``engines/vasp/`` 之后
由 :class:`~assayer.engines.vasp.adapter.VaspAdapter` 通过基类方法暴露，
cli 只问"这个引擎要哪些产物"。

``cli/commands/fetch.py`` 仍保留同名常量（re-export）以便既有测试与调用方不变。
"""

from __future__ import annotations

#: 默认拉回的产物。``POSCAR`` 是**输入结构**，看着多余，但弹性（IBRION=6）必须要有：
#: 那类作业结束时写进 ``CONTCAR`` 的是**最后一个形变胞**（实测 4 原子 fcc Al 的
#: 弹性步 CONTCAR 是 P4mm 四方），只有 POSCAR 才是零应变参考态。判晶系、算
#: 参考态残余压力都靠它，多拉 300 字节换掉一个静默误判很划算。
DEFAULT_FILES: tuple[str, ...] = (
    "OUTCAR",
    "CONTCAR",
    "POSCAR",
    "CHGCAR",
    ".assayer_status",
    ".assayer_summary",
)

#: 按步骤名追加的产物：能带步的 EIGENVAL、DOS 步的 DOSCAR 只在对应步骤存在。
#: 不把它们塞进默认清单——对每个作业都去远端 stat 不存在的文件既慢又会让
#: "拉回失败"混进真正的错误里。
#:
#: 这里**故意不含 PROCAR**：PDOS 全部来自 DOSCAR 的 LORBIT=11 投影块，PROCAR 目前
#: 没有任何解析器使用它（实测真实样本 16.75 MB，是 DOSCAR 的 21 倍，也是每个 DOS
#: 作业最容易断的那次传输）。要 fat band 时再按需 ``--files`` 补拉，或先把解析器
#: 写出来再接进默认清单——先拉不用是纯浪费带宽。
STEP_OUTPUT_FILES: dict[str, list[str]] = {
    # KPOINTS 只有 ~800 字节，但它是能带图上 Γ/X/L 标签的**唯一**来源
    # （EIGENVAL 只写坐标、不写名字）；不拉它就画不出高对称点。
    "band": ["EIGENVAL", "KPOINTS"],
    # 输运两条路（有效质量/玻尔兹曼）都要 EIGENVAL：`assayer transport run:...` 直接
    # 读它。P3-11 真跑 boltztrap 配方时才暴露：步骤名是 `transport_mesh`，而旧映射
    # 只认 `band`，fetch 完 EIGENVAL 根本不在本地（作业成功、命令却说"没有 EIGENVAL"）。
    "transport_mesh": ["EIGENVAL"],
    "band_fine": ["EIGENVAL", "KPOINTS"],
    "band_patch": ["EIGENVAL", "KPOINTS"],
    "dos": ["DOSCAR"],
    # `cohp` 配方的 projection 步（LORBIT=11）：`doscar_projected` 解析器要 DOSCAR。
    # 此前这里只有 `dos` 一条，P3-12 的"解析器 → 产物"覆盖测试把它抓了出来。
    "projection": ["DOSCAR"],
    # 功函数要从 LOCPOT 的真空段取静电势；这个文件不小（板层 ~10 MB 量级），
    # 但只对应 `potential` 这一步，且没有它 `assayer workfunction run:` 无法工作。
    "potential": ["LOCPOT"],
}

#: 解析必需的文件（缺了就不能判定/不能算能量）。OUTCAR 必须是**完整**文件：
#: 摘要会丢掉最后一段 TOTAL-FORCE 块，最大受力就算不准。
REQUIRED_FILES: tuple[str, ...] = ("OUTCAR", ".assayer_status")

#: 缓存进 CAS ``outputs/`` 的产物（P3-01 未决项 2）。这些是"下游要当输入读"的文件：
#: CONTCAR 给几何、CHGCAR 给非自洽计算的电荷密度。
CACHE_PRODUCTS: tuple[str, ...] = ("CONTCAR", "CHGCAR")

#: 三源判定的证据文件（``status --poll`` 轮询时拉回，只取关键行摘要）。
EVIDENCE_FILES: tuple[str, ...] = ("OUTCAR", ".assayer_status", ".assayer_summary")


__all__ = [
    "CACHE_PRODUCTS",
    "DEFAULT_FILES",
    "EVIDENCE_FILES",
    "REQUIRED_FILES",
    "STEP_OUTPUT_FILES",
]
