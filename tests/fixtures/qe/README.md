# QE（pw.x）样本：来源、构造口径与每个文件覆盖什么
#
# **这些是真实输出，不是手工构造的**（2026-12-03 替换）：`test-host` 上
# QE 7.6（`/opt/qe-7.6`，AOCC 5.0.0 flang + OpenMPI 5.0.9）跑出来的原样文件。
# 采集命令（在测试机上、启用 QE 环境后，在样本目录运行）：
#
#   mpirun -np 4 pw.x -in converged.in  > converged.out
#   mpirun -np 4 pw.x -in notconverged.in > notconverged.out
#   mpirun -np 4 pw.x -in broken.in       > broken.out
#
# **脱敏口径**：`test-host` 是脱敏占位主机名（采样机的真实主机名不随仓库分发）；
# 输入与输出里的 `pseudo_dir` / UPF 路径已归一为占位路径 `/opt/qe-7.6/pseudo`
# （采样机上的真实安装前缀不随仓库分发）。
#
# 三个输入是同一份模板（2 原子 Si、fcc 原胞棱长 2.715 Å、`K_POINTS automatic 6 6 6`、
# `ecutwfc=40`/`ecutrho=320` Ry、`smearing='mv'` + `degauss=7.35e-4` Ry、
# `conv_thr=7.35e-8`、`forc_conv_thr=3.89e-4` Ry/bohr、`nstep=200`），只改一处：
# 未收敛样本 `nstep=3`、报错样本把 UPF 名改成不存在的文件。
#
# | 文件 | 覆盖 |
# |---|---|
# | `Si2_relax_converged.pw.out` | `vc-relax` 收敛：JOB DONE + `convergence has been achieved` + `bfgs converged in 4 scf cycles and 3 bfgs steps`；末态 2.735251316 Å（a=5.470503 Å）、P=0.01 kbar、墙钟 4.84 s |
# | `Si2_relax_converged.qe.in` | 配套输入（`calculation` 只能从这里读——pw.x **不回显** namelist） |
# | `Si2_relax_not_converged.pw.out` | 离子步未收敛：JOB DONE、SCF 收敛行都在，但**没有** `bfgs converged`（`nstep=3` 用尽，末步 `number of bfgs steps = 2`） |
# | `Si2_relax_not_converged.qe.in` | 配套输入（`nstep = 3`） |
# | `Si2_error.pw.out` | 真实致命错误块：`Error in routine readpp (1): file … not found` + `stopping ...`（缺赝势） |
# | `Si2_error.qe.in` | 触发上面错误块的输入（UPF 名不存在） |
# | `Si2_ok.assayer_status` | 提交脚本写回的心跳：**真实产物**，取自 2026-12-03 那次 `assayer submit`（测试平台）（run `Si-1204c5f4` 的 relax_cell 步，`EXIT_CODE=0`、`ELAPSED_SECONDS=18`） |
#
# ## 采集时踩到的三个坑（换机器重采前先看）
#
# 1. **`nstep` 与 `forc_conv_thr` 在 `&CONTROL`，不在 `&IONS`**（7.6 的
#    `Modules/input_parameters.f90:296` 可查）。放错 namelist 会直接
#    `bad line in namelist &ions` 退出——旧的手工样本正是把 `nstep` 写进了 `&IONS`，
#    所以它从来没被真的执行过。
# 2. **2 原子 Si 必须是 fcc 原胞**（`(0,a/2,a/2) (a/2,0,a/2) (a/2,a/2,0)`）。
#    写成"立方胞 5.43 Å + 两个原子 (0,0,0)/(¼,¼,¼)"得到的是简单立方、不是金刚石：
#    能量 −22.44 Ry（真值 −22.84）、压力符号错，`vc-relax` 会把晶胞一路压塌
#    （实测 3.65 Å + 剪切 0.91 Å）却仍报 `bfgs converged`。**"bfgs converged" 只说明
#    算法收敛了，不说明结构是对的**——这类错误只有对照总能/晶格常数才能发现。
# 3. **墙钟超过 1 分钟会印成 `3m35.12s`**（短作业才是 `4.84s`）。解析器原先只认
#    `[0-9.]+s`，长作业的 `walltime_seconds` 会静默变成 `None`。
#
# 重采口径：只换机器/版本，不改文件名与断言锚点；换版本要同时改
# `tests/test_qe_engine.py` 里的 `version` 与数值断言（能量、墙钟、k 点数、应力）。
