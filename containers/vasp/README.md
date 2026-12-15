# VASP 镜像：只有步骤，没有 Dockerfile

**为什么这里没有 `Dockerfile`**：把 `vasp_std` 打进镜像就是再分发二进制，VASP 的许可证
不允许。所以"VASP 镜像"只能由**持有许可证的机器**自己构建，镜像本身不对外分发。
仓库里放一个能构建的 `Dockerfile` 会让人误以为可以照着 `docker build` 出东西来——那是个
比"没有文件"更糟的暗示。

下面是在许可证持有者机器上的做法（**本仓库没有验证过**：当前没有
"许可证 + 容器运行时"同时具备的环境，所以这条路径没有任何实测证据）。

## 1. 镜像里放什么

与 QE 镜像同样的边界：镜像只装**引擎的软件栈**，作业脚本留在宿主机。

* MPI（与集群上 `mpirun`/`srun` 同一实现、同一 ABI）、
* 数学库（AOCL / MKL / OpenBLAS，取决于 VASP 是怎么编的）、
* 编译器运行时（gfortran 的 `libgfortran`、AOCC 的 `libomp`……）、
* `vasp_std` 本体。

## 2. 构建要点

1. **基础镜像与 VASP 的构建环境一致**（glibc 版本、MPI 版本）。VASP 是动态链接的，
   `ldd vasp_std` 里出现的每个库都必须在镜像里，且 ABI 兼容。
2. `COPY vasp_std /opt/vasp/bin/vasp_std`，不要 `RUN` 里重新编译——源码与编译器链的
   复现是另一个话题，镜像的职责是"把**这一个二进制**和它的库固定下来"。
3. 记录二进制与库的哈希：`sha256sum /opt/vasp/bin/vasp_std`。
4. 冒烟测试：`RUN vasp_std 2>&1 | head -5`（没有输入文件时 VASP 会打印版本然后退出）。

## 3. 赝势怎么办

**POTCAR 不进镜像**（同样是许可证约束）。平台配置里把宿主机的赝势库按**同一路径**
只读挂进去：

```yaml
env:
  container:
    runtime: apptainer
    image: /opt/images/vasp-6.5.0.sif
    binds:
      - /opt/vasp/6.5.0/pot:/opt/vasp/6.5.0/pot:ro
```

POTCAR 的**拼装**仍然在宿主机上由作业脚本按 `POTCAR.manifest.json` 完成
（`platforms/potcar_assembly.py`），容器只负责跑 `vasp_std`。这样许可证文件既不进镜像，
也不进容器。

## 4. 已知的坑

* **`mpi: outside` 是 apptainer 的默认**：宿主机 `srun`/`mpirun` 每个 rank 起一个容器。
  要保证镜像里的 MPI 与宿主机的 MPI **完全一致**（同版本、同 ABI），否则 `mpirun` 会把
  rank 送进容器但容器里的 `vasp_std` 连不上。
* **apptainer 默认继承宿主机环境**：宿主机 `source_scripts` 设的 `LD_LIBRARY_PATH`
  会把镜像里的库盖掉。要么 `extra_args: ["--cleanenv"]`，要么镜像里的库路径与宿主机一致。
* `#BSUB`/`#PBS`/`#SBATCH` 的资源指令**照旧写在宿主机侧**（容器不知道调度器），
  容器只出现在"运行引擎"那一条命令里。
