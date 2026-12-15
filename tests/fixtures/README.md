# tests/fixtures —— 真实格式样本（口径必须写清楚）

这些文件是**解析器回归**的输入，全部按真实输出格式写；数值是固定样本，
不是"看起来像"的占位符。

## 目录

| 路径 | 内容 | 用于 |
|---|---|---|
| `structures/Si2.POSCAR` | 2 原子 Si 原胞（a=5.43 Å，金刚石结构的原胞） | 结构指纹、渲染、基准算例 |
| `outcar/Si2_relaxed_converged.OUTCAR` | 收敛的 OUTCAR（含 `reached required accuracy`） | `outcar_vasp` 解析器正例 |
| `outcar/Si2_not_converged.OUTCAR` | **作业成功但计算未收敛**的 OUTCAR（缺收敛标记） | 三源交叉判定的反例（全局判据 3） |
| `outcar/Si2_ok.assayer_status` | 提交脚本写回的远端自检文件 | `parse_assayer_status` + 退出码判定 |
| `potcar/POTCAR.spec` | **只有索引与哈希**的赝势清单 | POTCAR 合规性测试（全局判据 5） |
| `eigenval/EIGENVAL.Si2_band_line_mode.gz` | **真实运行输出**（test-host，2026-11-22，`band_structure` 配方：814 个 k 点线模式，间接带隙 0.6107 eV），见同目录 `README.md` | 线模式能带解析、`line_path` 判别、带隙回归 |
| `eigenval/EIGENVAL.Ga35B1_kmesh.gz` | **真实 VASP 输出**（315 个 k 点 × 12 条带，Ga35B1 超胞）：来自 pymatgen 的 VASP 测试样本库（MIT），见同目录 `README.md` | 等权 k 网格的格式回归、`mesh` 判别 |
| `doscar/DOSCAR.Si2_lorbit11_real.gz` | **真实运行输出**（test-host，2026-11-22，`dos_projected` 配方：NEDOS=3000、LORBIT=11、DOS 带隙 0.636 eV），见同目录 `README.md` | 真实投影块识别（重复首部行）、PDOS 聚合、DOS 带隙 |
| `doscar/DOSCAR.Si2_lorbit11` | 脚本生成的格式忠实样本（2 个 Si、NEDOS=101、9 列 lm 投影、捕获份额 0.8），见同目录 `README.md` | `doscar_projected` 解析器正例、列错位回归 |
| `doscar/DOSCAR.Si2_ispin2_lorbit11` | 同上，ISPIN=2（5 列总 DOS + 18 列投影） | 自旋通道解析 |
| `benchmark/Si2_relax_ions/` | 测试主机（占位名 `test-host`）上一次真实基准算例的可跟踪证据切片 | P0-11 离线复验 |
| `structures/Al111_O_fcc.POSCAR` / `Al111_O_hcp.POSCAR` | Al(111) 2×2 四层 + 1 个 O（fcc / hcp hollow，底面两层固定，真空 16 Å） | `adsorption` / `neb` 示例算例的输入 |
| `catalysis/adsorption/` | **真实运行输出**（test-host，2026-11-25：Al(111)-O 的板层、fcc、hcp、O₂、O 原子五个作业；OUTCAR 切片保留能量/力/收尾块） | 吸附能的三项相减、EDIFF 一致性门限、组成核对 |
| `catalysis/neb_h2/` | **真实原生 NEB 目录**（test-host，VASP 6.5.0 的 `chain.F`，`IMAGES=2`、`np=2`；H₂ 拉伸的机制探针） | 镜像目录识别、端点无 OUTCAR、`energy of chain` 恒为 0、力从 `TOTAL-FORCE` 块读 |
| `stability/formation_NiAl/` | **真实能量切片**（test-host，2026-11-22：NiAl B2 与 fcc Ni/Al 的静态 OUTCAR 抬头 + 收敛行 + `TOTEN` + 收尾，含真实 `.assayer_status`） | NiAl 形成能回归（E_f = −0.656727875 eV/atom，断言到 1e-8）；见同目录 `README.md` |

## 脱敏占位约定

- 夹具里的 `test-host` 是**脱敏占位主机名**（`HOST=test-host`、平台名与命令示例同此）；
  采样机的真实主机名/路径不随仓库分发。
- QE 样本（`qe/*.qe.in`、`qe/*.pw.out`）里的 `pseudo_dir` 与赝势文件路径已归一为占位路径
  `/opt/qe-7.6/pseudo`；真实数值、日期、run ID 等 provenance 保留不变。

## 三条硬规矩

1. **绝不入库真实 POTCAR**：VASP 许可证约束（设计文档 §8.2 / 全局判据 5）。
   `.gitignore` 已排除 `POTCAR` 与 `POTCAR.*`（只放行 `POTCAR.spec`）；
   `tests/fixtures/potcar/` 里只有索引文件。新增样本前先跑
   `git status --short` 确认没有被跟踪的赝势正文。
2. **样本里的物理数值要可追溯**：OUTCAR 里的能量/受力是**手写的固定样本值**
   （用于断言解析器抽取正确），不是某次真实计算的结果；真实算例的价值在于
   "格式真实"。P0-11 起基准算例的真实能量由测试主机上的实际计算产生，
   其 POTCAR 只引用哈希索引。
   `catalysis/` 下的两组样本**是真实能量**（取自 test-host 的实际作业，只把 OUTCAR
   切成"抬头 + 关键块 + 收尾"），所以它们同时承担"物理数值回归"——改解析器时
   这些数会跟着一起错，这正是我们想要的报警方式。
3. **不要在样本里放真实的内网主机名/路径/账号**：`Si2_ok.assayer_status` 里的
   `HOST=test-host` 是脱敏占位主机名（见上节），不含凭据；POTCAR_ROOT 之类路径不出现在样本里。

## 怎么重新生成结构样本

```python
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar

a = 5.43
lattice = Lattice([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
structure = Structure(lattice, ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
Poscar(structure, comment="Si2 primitive cell -- assayer 回归样本").write_file(
    "tests/fixtures/structures/Si2.POSCAR"
)
```

生成后请核对：`Structure.from_file(...).volume` 应等于 `a**3 / 4 ≈ 40.03 Å³`。
