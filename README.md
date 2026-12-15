# 验方 Assayer

**配方驱动的材料 DFT 编译与验收系统**（CLI 命令 `assayer`）：把「材料 + 想算什么 + 在哪台超算」编译成
可审查的作业 DAG，再投递、轮询，并按**三源证据**判定是否**真算对**。

材料 DFT 的日常事故很少是「跑不动」，而是**跑了但没算对**：ENCUT 不足、k 点太稀、泛函与赝势不匹配、
作业被墙钟砍掉却只看到 `COMPLETED`。

- 计算类型抽象成**配方**（`recipes/*.yaml`）而不是脚本：物理知识只有一个住所；
- 选择 = **约束求解 + 加权打分 + 冲突解释**：分数不够或前两名太近就**拒绝静默选择**；
- `plan()` 与 `submit()` 分离：提交前能先审查清单与选择理由；
- 收敛判定 = **调度器状态 + 退出码 + 引擎证据**（OUTCAR / `pw.out`）三方一致，`converged = false`
  的结果**一律不进结果库**；
- 相同输入命中内容寻址缓存（CAS）不重复计算；被墙钟/节点故障中断的作业自动判断能否续算。

## 安装

**前提**：Python **3.12**（钉版依赖里的 `contourpy 1.4.0` 要求 ≥3.12）。Linux（Debian/Ubuntu）还要装
venv 组件，否则 `python3 -m venv` 会报 `ensurepip is not available`：

```bash
sudo apt install python3.12-venv        # 没有该包名时用 python3-venv
```

**方式 A：源码 + 可编辑安装（推荐）**

```bash
git clone https://github.com/larryanyuql/assayer.git assayer && cd assayer
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/assayer --version            # assayer 0.2.1
```

Windows 把 `python3` / `.venv/bin/` 换成真解释器与 `.venv\Scripts\`。

**方式 B：安装维护者提供的发布包（可选）**

公开仓库**不含** wheel 与 sdist；发布包由维护者分发（0.2.1 的文件名形如 `assayer-0.2.1-py3-none-any.whl`
与 `assayer-0.2.1.tar.gz`）。wheel 里只有依赖下界，钉版要单独装；拿到 sdist 时解包到 `assayer-0.2.1/`
目录后，按方式 A 装依赖并 `pip install -e . --no-deps`。

```bash
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-deps assayer-0.2.1-py3-none-any.whl
```

> `--no-deps` 是刻意的：依赖已按锁文件装好，不要再让 pip 重新解析版本区间。

## 五分钟上手（离线，不需要集群）

```bash
assayer doctor                                   # 本机自检，逐项给结论
assayer recipes list                             # 内置配方（十大计算类型）
assayer plan examples/Si2_relax.yaml --explain   # 作业 DAG + 打分 + 参数解析轨迹
assayer submit examples/Si2_relax.yaml --dry-run # 只渲染输入与清单，不连远端
```

`--dry-run` 会把渲染产物落到运行目录，先看再交；确认后把 `--dry-run` 换成 `--yes` 即为真提交
（平台必须可用）。配置自己的集群见[用户手册](docs/用户手册-0.2.1/03-配置.md)。

## 质量门

本地与 CI 跑同一组命令（GitHub Actions 见 `.github/workflows/ci.yml`）：

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
lint-imports                 # 依赖方向契约（[tool.importlinter]）
python -m pytest -q
python -m pytest -q -m benchmark
```

> CI 在质量门前还会先跑两条守卫：`git ls-files -z | xargs -0 python scripts/check_no_potcar.py` 与
> `git ls-files -z | xargs -0 python scripts/check_no_secrets.py`；本地可用 pre-commit 钩子等价执行（见下「开发」）。

## 关键判据落在哪里

| 判据 | 落点 |
|---|---|
| 计算类型是配方不是脚本 | `recipes/builtin/*.yaml`；`registry/` 负责分层覆盖与 Schema 校验 |
| 选择可审查、拒绝静默选择 | `selector/`（filter → closure → parameters → score → explain） |
| 打分权重不硬编码 | `src/assayer/config/scoring.yaml` |
| 规划与提交强制分离 | `cli/commands/plan.py` + `state/guards.py::require_planned` |
| 三源交叉判定 | `engines/vasp/parser.py::convergence_report_from_outputs`（QE 侧同契约） |
| `converged = false` 不写结果库 | `state/guards.py::require_converged`（SQLite 与 CAS 共用） |
| POTCAR 只维护索引与哈希 | `engines/vasp/potcar.py`（真实文件永不入库、不分发） |
| 提交前拦下物理事故 | `engines/vasp/validators/`（泛函↔赝势、+U、磁初始化、ENCUT、k 密度、真空层、成本） |
| 依赖方向只「上层 → 下层」 | `pyproject.toml` 的 `[tool.importlinter]`（8 条契约） |
| 相同输入不重复计算 | `planner/` 标 `cache_hit`，`submit` 默认跳过；`--force` 强制重算 |
| 中断作业续算 / 抢占重排 | `cli/commands/resume.py` + `engines/vasp/restart.py` + 平台 `retry:` 预算 |
| 提交状态不明绝不自动重提 | 远端提交标记 + `assayer reconcile` 人工裁决 |

## 架构

```text
src/assayer/
├─ models/        数据模型（地基，零内部依赖）
├─ registry/      配方加载 / 分层覆盖 / Schema 校验
├─ selector/      L1 选择核心：filter / closure / parameters / resources / score / explain
├─ planner/       L2 规划编排：DAG / 指纹
├─ engines/       L3 引擎：base.py 契约、registry.py 注册表、vasp/、plugins/qe/
├─ platforms/     L4 平台：ssh 传输 + local/slurm/pbs/lsf 适配器 + 容器前缀
├─ state/         SQLite + 状态机 + CAS（被动持久层）
├─ analysis/      L5 派生分析：带隙/直接性、DOS 统计、能带图与 DOS 图
└─ cli/           唯一组合根：命令 + 运行上下文
```

**插件位**：新增引擎只加 `engines/plugins/<名>/`（渲染骨架与运行规范留在引擎侧，平台只执行
`assayer.job.json`）；新增调度器只在 `platforms/registry.py` 加一行映射（提交脚本名由适配器声明）。
`selector/`、`planner/`、`state/` 不知道任何具体引擎/调度器的名字——这一点由源码级守卫用例
（`tests/test_plugin_slot.py`）与 import-linter 契约共同钉住。

## 平台配置

内置平台是**占位模板**（`src/assayer/config/platforms/`）：`local`、`generic_slurm`、`generic_pbs`、
`generic_lsf`、`qe_local`。真实站点配置放你自己的目录，优先级：项目 `$PROJECT/config/platforms/` >
用户 `~/.assayer/config/platforms/` > 内置。**内置平台只是占位模板，不含真实主机连接信息**；示例与测试夹具
中的主机名统一用 `test-host` 等占位（真实主机名、账号与路径不随仓库分发）。

容器（docker / podman / apptainer）是**平台属性** `env.container`：只把引擎调用包进容器，
作业脚本、心跳、上游等待仍在宿主机。见[用户手册 3.5](docs/用户手册-0.2.1/03-配置.md)。

## 用户手册

[`docs/用户手册-0.2.1/`](docs/用户手册-0.2.1/README.md)：安装与自检、核心概念、配置、标准流程、
批量与工作流、分析命令、命令参考、故障排查与已知限制。

## 边界

- 0.2.1 是**首个公开版本**；能力边界见[手册 08](docs/用户手册-0.2.1/08-故障排查与已知限制.md) §8.9——
  那里列「没验证过」的东西，别当能力用。
- 真实调度器端到端只在 SLURM 上验过；PBS/LSF 适配器用模拟调度器验收过（证明命令形状与解析，
  不证明与真实 PBS/LSF 互通）；容器真跑在 docker 上验过。
- **VASP 的 POTCAR 受许可证约束**：本仓库只维护索引与哈希，不分发任何赝势文件。

## 许可

MIT，见 [LICENSE](LICENSE)。

## 开发

测试样本是**真实格式**（`tests/fixtures/`，含真实 VASP/QE 输出切片），所以不加集群也能回归解析器。

仓库根带 `.pre-commit-config.yaml`（公开树版，跨平台）：钩子全部是本地 `language: system`、
`entry: python ...`，直接使用**已激活 venv** 里的依赖。先按上面装好依赖并激活虚拟环境
（`.venv/bin/activate`；Windows 用 `.venv\Scripts\Activate.ps1`），再在仓库根运行：

```bash
pre-commit install
pre-commit run --all-files
```

钩子覆盖 POTCAR/密钥守卫、ruff（lint + format）、mypy、import-linter 与 pytest；基准算例由 CI 额外运行
（`python -m pytest -q -m benchmark`）。质量门命令与 `.github/workflows/ci.yml` 一致，CI 另在安装依赖后先跑
两条守卫。
