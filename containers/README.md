# 容器镜像（P5-03）

容器化运行环境的**镜像定义**。镜像里装的是**引擎的软件栈**（MPI、数学库、编译器运行时），
不是 assayer 本身：作业脚本、心跳（`.assayer_status`）、上游等待仍然留在宿主机
（为什么这样切，见 `assayer/src/assayer/platforms/container.py` 的模块文档）。

| 目录 | 内容 | 状态 |
|---|---|---|
| `qe/` | Quantum ESPRESSO 7.6 的 `Dockerfile`（源码在构建上下文里，sha256 校验） | **已构建并真跑验收**（2026-12-03） |
| `vasp/` | VASP 镜像的**步骤说明**（不提供 Dockerfile，理由见该目录 README） | 未构建：需要许可证持有者自己的源码包 |

## 为什么仓库里不放镜像，也不放源码包

* **VASP**：把 `vasp_std` 打进镜像就等于再分发二进制，违反许可证。正确做法是在持有许可证的
  机器上构建、镜像不对外分发；所以这里只写步骤。
* **QE**：源码是开源的，但 50 MB 的 `tar.gz` 不适合进 git。做法是**把源码包放在构建上下文里**、
  用 `sha256` 钉住它——"用哪份源码"因此是显式的、可核对的，而不是构建时随手 `curl` 一个 `latest`。

## 构建 QE 镜像

```bash
cd containers/qe
curl -L --retry 20 -C - -o qe-7.6.tar.gz \
  https://gitlab.com/QEF/q-e/-/archive/qe-7.6/q-e-qe-7.6.tar.gz
sha256sum qe-7.6.tar.gz          # 必须与 Dockerfile 里的 QE_SHA256 一致
docker build -t assayer/qe:7.6 --build-arg JOBS=16 .
docker run --rm assayer/qe:7.6 pw.x -h | head -3
```

`--build-arg BASE_IMAGE=…` 可以换基础镜像（默认 `ubuntu:24.04`）。如果构建环境拉不动
Docker Hub 的大层，可以用 `debootstrap` + `docker import` 先造一个本地基础镜像
（如 `assayer/base:24.04`），再 `--build-arg BASE_IMAGE=assayer/base:24.04` 构建；这不影响镜像内容。

转成 Apptainer 镜像（HPC 侧）：

```bash
docker save assayer/qe:7.6 -o qe-7.6.tar
apptainer build qe-7.6.sif docker-archive://qe-7.6.tar
sha256sum qe-7.6.sif            # 这个哈希就是 image_digest
```

## 平台配置怎么用

```yaml
env:
  executables:
    qe: pw.x
  mpi_launcher: mpirun
  mpi_flags: ["-np", "{cores}", "--bind-to", "none"]
  container:
    runtime: docker            # 或 apptainer / singularity / podman
    image: assayer/qe:7.6
    mpi: inside                # docker 只能 inside；apptainer 默认 outside
    binds:
      - /opt/qe/pseudo:/opt/qe/pseudo:ro
    image_digest: sha256:…     # 钉住内容哈希；对不上就是硬错误
```

`assayer doctor --remote --platform <名字>` 会报"容器运行时/镜像/哈希"三项，
`assayer submit` 会在提交前再探测一次并**拒绝**在容器不可用时提交；
探测到的 `runtime/image/digest` 会写进 `runs.metadata`，并随每条结果进溯源
（`assayer results` 的 `溯源完整`、`assayer export --format json` 的 `provenance.container`）。

## 已知边界

* 镜像只保证**引擎的软件栈**。宿主机侧的 `source_scripts` 仍然会执行，apptainer 会继承
  宿主机的整个环境（包括 `LD_LIBRARY_PATH`）——镜像自带库时用 `extra_args: ["--cleanenv"]`
  隔断，docker/podman 不存在这个问题。
* 作业目录按 `$PWD:$PWD` 挂进容器，所以**作业目录不能含空白**（远端目录是
  `~/assayer_runs/<run_id>/<step>`，本来就不含）。
* 容器内的路径必须与规划期写进输入文件的路径**逐字一致**（`pseudo_dir`、`POTCAR_ROOT`）：
  这就是为什么挂载一律"同路径"，不要用 `/mnt/...` 这类改名的挂法。
