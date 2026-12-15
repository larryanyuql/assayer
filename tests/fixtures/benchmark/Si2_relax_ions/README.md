# 基准算例随仓库留证（P0-11 的"离线可复验"部分）

这里保存测试主机（脱敏占位名 `test-host`，见 `../README.md` 的脱敏占位约定）
**上一次真实基准算例运行的可跟踪证据**，让克隆仓库的人不需要集群也能：

1. 用真实的 VASP 输出格式回归 `engines/vasp/parser.py`；
2. 核对 `tests/test_benchmark.py` 里 `REAL_RUN_REFERENCE` 的参考值确实来自这次运行。

## 来源

| 项 | 值 |
|---|---|
| 运行 | `Si/structure_optimization:relax_ions`（2 原子 Si 原胞，a = 5.43 Å） |
| 日期 / 主机 | 2026-10-01T13:34:22Z，`test-host` |
| VASP | vasp.6.5.0 16Dec24 |
| 计算方法 | PBE，ENCUT 400 eV，Γ 居中 **13×13×13**（84 个不可约 k 点），NBANDS 12，ISIF 2 |
| 结果 | 总能 **-10.84437567 eV**；`reached required accuracy`；最大受力 ≈ 0 eV/Å |
| POTCAR | `PAW_PBE Si 05Jan2001`，SHA256 `2a6df1c19701e5d97aaa59e5470b14653ddbd76935b76dacdd8792eb2eba252c` |

## 文件与提取方式

原始运行产物在本地验收目录（被 gitignore、不随仓库分发），
所以把可复验的最小集合固化到这里：

- `OUTCAR`：从原始 OUTCAR（SHA256 `d342b759…`，2,781 行）**原样抽取两段**——第 1–29 行
  （版本、INCAR、POTCAR 头）与第 2695–2775 行（终态晶格、最后一个 `TOTAL-FORCE` 块、
  `free energy TOTEN`、`reached required accuracy`、计时）。未改动任何一行内容。
- `.assayer_status`：原样复制（SHA256 `6b12ca72…`），含 `EXIT_CODE=0` / `CONVERGED=1`。
- `CONTCAR`：原样复制（SHA256 `1d7c4202…`），晶格 2.715×(0,1,1)，体积 40.0258 Å³。
- `KPOINTS`：原样复制，最后一行 `13 13 13`。

## 参考值的口径

同一个小原胞对 k 网格很敏感（2026-10-01 实测）：

| k 网格 | 总能 |
|---|---|
| Γ 居中 8×8×8（手工验收） | -10.84056064 eV |
| Γ 居中 13×13×13（配方默认） | **-10.84437567 eV** |

两者差 **3.8 meV**，在原用例 ±5 meV 容差内——所以"参考值取自 8×8×8、用例实际跑 13×13×13"
会让断言分不清两种网格（这正是 P0-11 被指出的问题）。现在：

- `REAL_RUN_REFERENCE` 钉的是 **13×13×13** 的实跑值；
- `test_benchmark_resolved_parameters_are_pinned` 与真实算例都先断言 k 网格是 13×13×13；
- 8×8×8 的值只作为历史对照保留在 `test_benchmark.py` 的 docstring 与
  `HISTORICAL_8X8X8_ENERGY_EV` 常量里，不参与断言。

## 怎么更新

重跑 `ASSAYER_BENCH_NETWORK=1 pytest -q -m network` 后，用新的 `outputs/OUTCAR` 同两段抽取
替换本目录文件、同步 `REAL_RUN_REFERENCE` 与本表；**不要**改抽取规则（否则离线回归的输入面会变）。
