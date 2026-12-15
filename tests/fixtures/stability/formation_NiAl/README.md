# 稳定性真实样本（P3-11 补）

`formation_NiAl/` 是从测试主机（脱敏占位名 `test-host`）真实作业（2026-11-22，VASP 6.5.0 / PBE / ENCUT=400）
的 OUTCAR 里切出来的**能量证据切片**：抬头 40 行 + `NSW` 回显 + 电子步收敛行 +
`free  energy   TOTEN` + `General timing`。能量是真实计算的终值，不是手写样本；
切片规则见下，改切片会改变断言。

| 文件 | 来源 run / step | 真实能量（eV） |
|---|---|---|
| `NiAl.OUTCAR` | `AlNi-7a8c018f` / `AlNi/formation_energy:static`（2 原子 B2） | **−10.55098913** |
| `Ni.OUTCAR` | `Ni-1074b70b` / `Ni/formation_energy:static`（1 原子 fcc） | **−5.49116484** |
| `Al.OUTCAR` | `Al-dea699e0` / `Al/formation_energy:static`（1 原子 fcc） | **−3.74636854** |

由这三个数得到 NiAl 的形成能：

```
E_f = −10.55098913 − (−5.49116484 − 3.74636854) = −1.31345575 eV
E_f/atom = −0.656727875 eV/atom
```

`tests/test_regression_real.py::test_formation_energy_from_real_cluster_outcar_slices`
把它钉到 1e-8 eV；同一批作业的完整结论另见本地验收留档（不随仓库分发）。

配套的 `.assayer_status` 是真实远端自检文件（含 `EXIT_CODE=0`、`CONVERGED=1`、
POTCAR 内容哈希）；**没有**存入 POTCAR 正文（许可证约束，见 `tests/fixtures/README.md`）。

> 为什么不直接 `parse_vasp_outputs`：那个函数要求"调度器状态 + 退出码 + OUTCAR"
> 三源齐全，而 `local` 平台没有调度器（`SchedulerState.UNKNOWN` 是设计上的诚实回答）。
> 这里用 `parse_outcar` 取能量 + 自己核对 `NSW=0` 与电子步收敛行，判据写得比
> "整份作业收敛"更窄，正好是形成能需要的部分。
