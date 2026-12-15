# EIGENVAL 真实样本（P3-01）

## 一、Si 线模式能带（自己跑出来的真实算例）

| 项 | 值 |
|---|---|
| 文件 | `EIGENVAL.Si2_band_line_mode.gz`（gzip，56,254 字节） |
| SHA256 | `66a85351a4fa9224116d42bd48957c805a20b2e7eeb2465c852aa1df6b375668` |
| 配套 KPOINTS | `KPOINTS.Si2_band_line_mode`（781 字节，SHA256 `0a067e8839842da4cbda2a8dd535b832862229eeea7ccc60b48feeb51f24ca64`） |
| 来源 | **`assayer submit examples/Si2_band.yaml --platform test-host`（run `Si-4d1ef6d0`，2026-11-22（修复后的干净重跑；`Si-bec3c7bc` 是修复前那次，数值完全相同））** |
| 计算 | VASP 6.5.0，PBE，ENCUT 400，Si2 原胞；SCF 13×13×13 → `ICHARG=11` 线模式（11 段 × 74 点 = 814 个 k 点），12 条带 |
| 结果 | **间接带隙 0.610726 eV**（VBM 5.613535 eV @Γ；CBM 6.224261 eV，k 序号 61）；Γ 点直接跃迁 2.55728 eV；E_F = 5.8586 eV |
| 用途 | 线模式解析、`kpoint_sampling=line_path`、带隙/带边回归；**高对称点标签**（KPOINTS 顶点名 → 图上 Γ/X/W/K/L/U）；`tests/test_electronic_structure.py::test_si_line_mode_band_gap_from_real_run`、`::test_kpoint_labels_align_with_real_line_mode_eigenval` |

> 这份样本同时是 **KPOINTS 线模式格式**的回归证据：早先把 pymatgen 已插值的整条
> 路径（461 个点）当顶点写进去，VASP 打印
> `Generated 461 points on each line segment, for a total of 0 k-points` 并以
> `NKPTS=0` 跑完（退出码 0、EIGENVAL 只有 195 字节）。正确格式是"坐标在前、
> 标签在后 + 顶点按段成对出现"，见 `engines/vasp/kpoints.py::_render_line`。

## 二、Ga35B1 k 网格样本（pymatgen 测试库）

| 项 | 值 |
|---|---|
| 文件 | `EIGENVAL.Ga35B1_kmesh.gz`（gzip，24,170 字节） |
| SHA256 | `16870a189826d97002a37b2b74d203b7b286133100ba66ed1e58f2517a0944f1` |
| 原始位置 | `https://github.com/materialsproject/pymatgen-test-files/blob/main/io/vasp/outputs/EIGENVAL.gz`（raw 下载） |
| 许可证 | 仓库为 MIT（Copyright © 2026 Materialyze.AI）；样本由 pymatgen 用于其 VASP 输出解析测试 |
| 内容 | **真实 VASP 输出**：`SYSTEM` = `Ga35B1 0 Supercell`；NELECT=16、NKPTS=315、NBANDS=12；ISPIN=1 |
| 用途 | 等权 k 网格的格式回归 + `kpoint_sampling=mesh` 判别 |

参考值（pymatgen 独立实现 `Eigenval.eigenvalue_band_properties`）：

```
gap = 6.415331 eV,  cbm = 7.558745 eV,  vbm = 1.143414 eV,  is_direct = False
```

`tests/test_electronic_structure.py` 把这三条钉成断言（容差 1e-3 eV）。
**注意**：pymatgen 的 `is_direct` 判据是"VBM 与 CBM 是否同一个 k 点"，本仓库用的是
"基本带隙 == 最小直接跃迁"，两者在本样本上一致（都判间接）；差异只在简并谷/
等价带边这类边界情形，判据口径写在 `analysis/band.py` 的模块 docstring 里。

## 二b、bcc Fe 自旋样本（ISPIN=2，自己跑出来的真实算例）

| 项 | 值 |
|---|---|
| 文件 | `EIGENVAL.Fe1_band_ispin2_real.gz`（gzip，118,056 字节；原始 762,222 字节） |
| SHA256 | `ba85392dd935a4adf37e9436d29cdf54825a97dbc7dd6509722707ac0b188b74` |
| 来源 | **`assayer submit examples/Fe1_band.yaml --platform test-host`（run `Fe-cdef67c0`，2026-11-22）** |
| 结构 | bcc Fe **原胞**（1 原子，a=2.87 Å）：`tests/fixtures/structures/Fe1.POSCAR` |
| 计算 | VASP 6.5.0，PBE，ENCUT 400，ISPIN=2，MAGMOM=5，SCF 14³ 网格（ISMEAR=-5）→ `ICHARG=11` 线模式（SC 路径，917 个 k 点），12 条带，NELECT=8 |
| 首行 | `1 1 1 2` —— **第 4 字段才是 ISPIN**（第 3 字段是 NCDIJ，自旋极化时仍是 1） |
| 参考值 | Γ 点第 2 条带 E↑=3.451232 / E↓=5.482001（交换劈裂 ~2 eV）；Σ occ↑=5.1619、Σ occ↓=2.8381 ⇒ 磁矩 **2.3238 μB**（PBE bcc Fe 文献 2.2–2.3）；金属（分数占据，`gap_ev=0`、`gap_type=None`） |
| 用途 | **真实 ISPIN=2 五列解析**、自旋电子数校验、金属判据、磁矩口径；`test_fe_ispin2_*` 四条用例 |

> 这份样本是两个真缺陷的现场证据：① 旧解析器按 4 列读自旋文件（把 `E↓` 当 `占据↑`）；
> ② 首行的 ISPIN 在第 4 字段而不是第 3 字段——按第 3 字段读会把**每一条**真实的
> ISPIN=2 文件判成"3 列"然后整份拒绝。两条都已修，用例 `test_fe_ispin2_header_*` 与
> `test_eigenval_*` 钉住格式契约。

## 三、格式陷阱：ISPIN=2 是 **5 列**，不是 4 列

`EIGENVAL` 每条带的列数**只由 ISPIN 决定**，两种形状都是精确的：

| ISPIN | 列数 | 列序 |
|---|---|---|
| 1 | 3 | `序号  E  占据数` |
| 2 | 5 | `序号  E↑  E↓  占据↑  占据↓` |

**首行字段**：VASP 6.5 实跑是 `NIONS NIONS NCDIJ ISPIN`（Fe 样本 `1 1 1 2`）——
第 3 字段不是 ISPIN。所以解析器**以带行列数为准**（3/5），首行字段只作提示
（用于拒绝非共线/自旋轨道与"标着 ISPIN=2 却只有 3 列"的截断文件）。

`E↓` 插在 `E↑` 与两个占据数**之间**。早期解析器按"3 列 + 自旋多一列占据数"（即 4 列）
处理，会把 `E↓` 当成 `占据↑`、让两个通道共用同一个能量，**而且不报错**——任何磁性
算例都会静默产出错误能带（2026-11-22 本地复现）。现在 `parse_eigenval` 按 ISPIN
校验精确列数，不符即抛 `EigenvalFormatError`；ISPIN 不是 1/2（非共线/自旋轨道）也拒绝。

合成样本（`tests/test_electronic_structure.py::make_eigenval`）按上表写真实列序，
**不提供 4 列选项**：4 列不是 VASP 的输出，把它当契约只会掩盖缺陷。

## 四、怎么更新

替换文件时同步本 README 的 SHA256 与上表，并重跑
`pytest tests/test_electronic_structure.py -q` 看参考值是否仍需调整容差。
真实算例样本的截取规则：**原样 gzip，不改一行**（能量/Fermi 能等数值都由测试
断言固定，改文件必然改变断言）。

## 五、已知缺口（P3-11 补）

- 真实自旋样本只有 bcc Fe（原胞）；缺 **AFM/亚铁磁** 与 **含 +U** 的自旋输出
  （AFM 逐位点反号 MAGMOM 目前请求 YAML 还表达不了，见 P3-06）。
- 缺其他晶系（六角/正交）的线模式样本：当前只有立方 Si 与 bcc Fe。

