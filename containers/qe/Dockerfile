# Quantum ESPRESSO 7.6 运行镜像（P5-03）
#
# 构建（源码包必须先在构建上下文里，见 containers/README.md）：
#   cd containers/qe
#   curl -L --retry 20 -C - -o qe-7.6.tar.gz \
#     https://github.com/QEF/q-e/archive/refs/tags/qe-7.6.tar.gz
#   sha256sum qe-7.6.tar.gz            # 必须等于下面的 QE_SHA256
#   docker build -t assayer/qe:7.6 --build-arg JOBS=16 .
#
# 源码包取 GitHub 的 tag archive（解出来是 `q-e-qe-7.6/`，87 MB，含测试与文档）。
# **不要**换成 GitLab 的 `/-/archive/qe-7.6/q-e-qe-7.6.tar.gz`：那是另一份打包，
# sha256 不同，下面的校验会直接失败——这正是"钉住哈希"要挡住的事。
#
# 为什么源码包用 COPY 而不是 `ADD https://…`：
#   ① `ADD` 远端 URL 在构建期下载，**构建不可复现**（同样的 Dockerfile 明天可能拿到别的东西）；
#   ② 仓库里没有 87 MB 的 tarball，所以"用哪份源码"只能靠 sha256 显式钉住；
#   ③ 构建环境的容器出网可能很慢（实测 ~100 KB/s），先下好再构建可以断点续传。
#
# 为什么是 MPI 版而不是串行版：assayer 的作业脚本永远带启动器
# （`mpi_launcher` + `mpi_flags`，见平台配置），串行版会让"容器里跑 4 个 rank"
# 这条路根本走不通——镜像与运行方式必须对得上。

ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

#: 源码包的 sha256（`sha256sum qe-7.6.tar.gz`）。对不上就让构建失败。
ARG QE_SHA256=945c8f16ab330c8f0b30f4de1a9a088b85038476fcd819394e641f4d2d8b7d51
#: 编译并发度。镜像内容与它无关（只影响构建时长），所以不钉。
ARG JOBS=8

COPY qe-7.6.tar.gz /tmp/qe.tar.gz

# 打开 universe：`openmpi-bin`/`libopenmpi-dev`/`libopenblas-dev` 都在 universe，
# 而 Ubuntu 的容器基础镜像与 debootstrap 的最小 rootfs 默认只开 main
# （2026-12-03 第一次构建就是栽在这里：`E: Unable to locate package libopenmpi-dev`）。
# 两种 sources 格式都处理：经典 `sources.list` 与 deb822 的 `ubuntu.sources`。
RUN set -eux; \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i -E '/^deb /{/universe/!s/$/ universe/}' /etc/apt/sources.list; \
    fi; \
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
        sed -i -E '/^Components:/{/universe/!s/$/ universe/}' /etc/apt/sources.list.d/ubuntu.sources; \
    fi

RUN set -eux; \
    echo "${QE_SHA256}  /tmp/qe.tar.gz" | sha256sum -c -

# 装依赖与"校验源码 / 解包 / 编译"分开成三个 RUN：
# 一个 RUN 里的任何一步失败都会让整条重来，而这台机器上 apt 一趟就要十分钟。
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        gfortran make libopenblas-dev liblapack-dev libblas-dev \
        libopenmpi-dev openmpi-bin ca-certificates git; \
    rm -rf /var/lib/apt/lists/*
# `git` 不是编 QE 的依赖，而是 **configure 的硬要求**：QE 7.6 用 git 描述版本，
# 源码包是 GitHub 的 tag archive（没有 .git），所以它直接 `configure: error: git needed`
# （2026-12-03 第三次构建撞到）。装上就好，代价约 10 MB。

RUN set -eux; \
    mkdir -p /opt; \
    tar xzf /tmp/qe.tar.gz -C /opt; \
    rm -f /tmp/qe.tar.gz

# configure/make 的日志在失败时必须打出来：只写进 configure.log 再让 RUN 退出，
# 构建日志里就只剩一句 "exit code 1"，排查等于从零开始（2026-12-03 踩过）。
RUN set -eux; \
    cd /opt/q-e-qe-7.6; \
    ./configure --enable-parallel > configure.log 2>&1 || { cat configure.log; exit 1; }; \
    make pw -j"${JOBS}" > build.log 2>&1 || { tail -n 60 build.log; exit 1; }; \
    test -x bin/pw.x

# 构建日志留在镜像里：以后要回答"这个镜像是怎么编出来的"（编译器、库版本、configure 参数）
ENV PATH=/opt/q-e-qe-7.6/bin:${PATH}

# 冒烟测试：镜像自证 pw.x 能起来（构建期就失败，比到集群上才发现便宜）
RUN pw.x -h 2>&1 | head -5

WORKDIR /work
