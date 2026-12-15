# DOSCAR 样本（P3-01）

本目录有两种口径的样本，**不要混为一谈**：

| 文件 | 口径 |
|---|---|
| `DOSCAR.Si2_lorbit11_real.gz` | **真实 VASP 输出**（test-host，2026-11-22，`dos_projected` 配方，LORBIT=11） |
| `DOSCAR.Si2_lorbit11`、`DOSCAR.Si2_ispin2_lorbit11` | **脚本生成的格式忠实样本**（`make_doscar.py`），用于 ISPIN=2 等真实样本还没覆盖的分支 |

## 一、真实样本

| 项 | 值 |
|---|---|
| 文件 | `DOSCAR.Si2_lorbit11_real.gz`（gzip，96,093 字节） |
| SHA256 | `f4ed2056d402ad683a70da5c1dadb3a3f0cd3192c0d03b0919b4610b6e3aa70c` |
| 来源 | run `Si-68b95f98`（修复后重跑；`Si-3611fc8f` 是修复前那次，数值相同）（`assayer submit examples/Si2_dos.yaml --platform test-host`，2026-11-22） |
| 计算 | VASP 6.5.0，PBE，Si2；13×13×13 SCF → `ICHARG=11` + `ISMEAR=-5` + `LORBIT=11` + `NEDOS=3000` |
| 内容 | NEDOS=3000、2 个 Si 离子、每离子 9 列 lm 投影（s/p_y/p_z/p_x/d×5）、E_F=5.61405851 eV |
| 用途 | 真实 DOSCAR 的投影块识别（**每个离子块前会重复一遍首部行**）、PDOS 聚合、DOS 口径带隙（0.636 eV） |

**关键物理事实（第一版搞错过）**：原子球内投影之和 **不等于** 总 DOS——间隙区
的态不归属任何原子。真实样本实测 `Σ PDOS / DOS` 在 0.18–0.45 之间，且恒有
`Σ PDOS ≤ 总 DOS`。因此：

* 真实样本的测试断言是 **"投影之和 ≤ 总 DOS"**（`test_doscar_real_si_projections_and_gap`）；
* 生成样本按 `CAPTURE_FRACTION = 0.8` 构造，测试断言"和 = 0.8 × 总 DOS"这个
  **已知构造关系**——它同样能抓列错位/轨道标签错。

## 一b、真实自旋样本（bcc Fe，ISPIN=2 + LORBIT=11）

| 项 | 值 |
|---|---|
| 文件 | `DOSCAR.Fe1_lorbit11_ispin2_real.gz`（gzip，162,552 字节；原始 864,309 字节） |
| SHA256 | `b0b75fb4b0f25139464903744196784238b7aecdee2789b3637a88c1d72a6ce6` |
| 来源 | run `Fe-8a3b6060`（`assayer submit examples/Fe1_dos.yaml --platform test-host`，2026-11-22） |
| 计算 | VASP 6.5.0，PBE，bcc Fe 原胞（a=2.87），ISPIN=2/MAGMOM=5，SCF `ISMEAR=-5` → `ICHARG=11` + `LORBIT=11` + `NEDOS=3000` |
| 内容 | NEDOS=3000、1 个 Fe 离子、**每能量 18 列投影**、5 列总 DOS（up/down + 两条积分列）、E_F=5.78318557 eV |
| 参考值 | DOS(E_F)：↑0.8209 / ↓0.2464；积分态数 ↑5.1115 / ↓2.8886（合计 8.0000 = NELECT，磁矩 2.22 μB）；E_F 处自旋极化率 **0.5383**；金属 |
| 用途 | **真实 ISPIN=2 投影布局**（`test_fe_ispin2_doscar_*`）、半金属判据、DOS 口径金属判定 |

**ISPIN=2 的投影列是按分量交错的**：`s↑ s↓ p_y↑ p_y↓ p_z↑ p_z↓ p_x↑ p_x↓ d_xy↑ d_xy↓ …`
（共 18 列），**不是**"9 列↑ 然后 9 列↓"。按块读会让 `ΣPDOS↓` 达到总 DOS↓ 的
1.9 倍（物理上不可能）；按分量交错读则两通道捕获率都在 0.82–0.98。
这是 2026-11-22 用这份真实样本撞出来的缺陷，旧版 `make_doscar.py` 与解析器
一起错在同一个假设上（自洽的错），所以合成样本里看不出来。

## 二、生成样本

2026-11-22 动手做 P3-01 时 `test-host` 离线，先按 VASP Wiki 的 DOSCAR 格式生成了
自洽样本（脚本与产物一起入库，改动会体现为 git diff）：

| 项 | 值 |
|---|---|
| 体系 | 2 个 Si（离子顺序 = `../structures/Si2.POSCAR`） |
| NEDOS | 101，能量网格 −10…+10 eV（步长 0.2） |
| E_F | 0.0 eV，落在带隙里（E_F 处总 DOS ≈ 2×10⁻⁴） |
| 总 DOS | 两个价带高斯峰（−4.0 / −2.0 eV）+ 一个导带峰（+3.0 eV） |
| 投影列 | 每离子 9 列（LORBIT=11 的 s + p_y/p_z/p_x + d_xy…x2−y2 的 lm 分解） |
| 投影份额 | 球内捕获 0.8（s 占其中的 20%，p 占 80%），d 为 0 |

`DOSCAR.Si2_ispin2_lorbit11` 是同一曲线按 0.6 / 0.4 分到自旋向上/向下的版本
（5 列总 DOS、每离子 18 列投影）。

样本里还刻意放了两类"块分隔行"（离子序号行 `1` 和空行）——真实 VASP 各版本对
块之间的分隔行写法不完全一致，解析器必须按"整行是否都是浮点数"识别数据块，
并且用"第一列等于总 DOS 能量网格起点"排除**重复的首部行**（真实样本就是这么
丢掉全部 PDOS 的）。

## 三、怎么重新生成（只针对生成样本）

```powershell
cd assayer
.\.venv\Scripts\python.exe tests\fixtures\doscar\make_doscar.py
```

脚本幂等（浮点固定 6 位小数），重跑后 `git status` 应当没有变化。

## 四、16 列的两义性（已知限制）

`LORBIT=11` 且含 f 元素时每自旋 16 列；LOBSTER 的 LCFO DOSCAR 也可以是 16 列。
DOSCAR 本身没有可靠字段区分两者，因此解析器只在"每自旋 1/3/4/9/16 列"这些
**能唯一对应**的情况下自动识别，其余列数一律抛 `DoscarFormatError` 并要求
用 `orbital_scheme=` 显式指定——宁可拒绝，也不猜轨道。

