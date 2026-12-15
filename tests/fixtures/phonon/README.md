# 声子样本（真实 OUTCAR 切片）

## 出处

| 项 | 值 |
|---|---|
| 计算 | 2026-11-23，test-host（VASP 6.5.0，PBE，PAW_PBE Si），400 eV，Γ 点，EDIFF=1E-8，ADDGRID，LREAL=.FALSE. |
| 体系 | fcc Si 惯用胞 2×2×2 = **64 原子**（边长 10.86 Å），实验晶格常数 a = 5.43 Å |
| 构型 | `disp_000` = 未位移参考；`disp_001` = 原子 0 沿 +x 0.015 Å；`disp_002` = 原子 0 沿 −x 0.015 Å |
| 为什么只有 3 个 | 金刚石结构的位移轨道只有 1 个（原子 0 沿一个方向），其余由 192 个空间群操作展开；不做约化要 384 次 SCF |
| 单构型耗时 | 约 3 分钟（8 核，mpirun --bind-to none） |

每个 `disp_*.OUTCAR` 只保留了 `POSITION / TOTAL-FORCE` 块（68 行），**去掉了** SCF 迭代、
能量与表头——解析器只需要这一块，切掉是为了让 fixtures 不进几 MB 的噪声。
`POSCAR` 是参考结构（64 原子）。

## 复现步骤

```bash
# 远端：三个构型各跑一次静态力（INCAR 见 recipes/builtin/phonon_forces.yaml 的 static_forces）
mpirun -np 8 --bind-to none vasp_std      # 每个 disp_*/ 目录各跑一次
```

```powershell
# 本地：把 disp_*/OUTCAR 与 POSCAR 收进一个目录后
assayer phonon "dataset:<目录>" --mesh 12 --plot phonon.png --out phonon.json
```

## 期望值（这条样本对应的物理结论）

| 量 | 本样本 | 实验 | 说明 |
|---|---|---|---|
| Γ 光学支 | 15.81 THz | 15.6 | PBE 略硬 |
| X 点 TA | 3.57 THz | 4.5 | 10.9 Å 超胞的有限尺寸误差（TA 对超胞最敏感） |
| 300 K 热容 | 19.79 J/(mol-atom·K) | 20.0 | 谐近似 + 无量子核效应 |
| 300 K 熵 | 19.36 J/(mol-atom·K) | 18.8 | |
| 虚频 | 无（最小 −0.000 THz） | — | P3-04 的验收判据 |

**反例（不要用 16 原子超胞）**：7.7 Å 超胞给出 Γ 光学 17.54 THz、X 点 TA **−4.10 THz**。
虚频在这里不代表结构不稳定，只代表超胞太小——这是 P3-04 踩得最深的坑。
