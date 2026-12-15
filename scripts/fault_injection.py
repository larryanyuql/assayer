r"""故障注入验收脚本：按场景跑离线注入用例，打印清单与结论。

P2-06 的交付物是"故障注入脚本/清单"；P2-07 追加"提交状态不明 → 对账闭环"场景。
这里的场景全部**离线**可跑（假远端 + 调度器状态 + 按命令注入异常）；真集群上的
kill 作业由调度器状态模拟，不需要联网。

用法（在 ``assayer/`` 目录下）：

```powershell
.\.venv\Scripts\python.exe scripts\fault_injection.py           # 跑全部场景
.\.venv\Scripts\python.exe scripts\fault_injection.py --list    # 只列清单
.\.venv\Scripts\python.exe scripts\fault_injection.py --pause   # 每个场景后暂停（演示用）
```

退出码：0 = 全部场景通过；1 = 有场景失败（可直接接进 CI）。

清单里每个场景对应 ``tests/test_fault_injection.py``、``tests/test_crash_recovery.py``
或 ``tests/test_recovery_closure.py`` 里的可执行用例——**清单不是承诺，是会被真的执行的东西**。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: (场景名, 注入什么故障, pytest 参数)
SCENARIOS: list[tuple[str, str, list[str]]] = [
    (
        "kill 作业 → 断点续算",
        "调度器报 TIMEOUT/NODE_FAIL/PREEMPTED",
        ["tests/test_fault_injection.py", "-k", "kill_job"],
    ),
    (
        "轮询期断网 → 下一轮恢复",
        "远端读命令第一次抛 ConnectionError",
        ["tests/test_fault_injection.py", "-k", "network_drop_during_poll"],
    ),
    (
        "续算提交期断网 → 停手待对账",
        "续算的 sbatch 抛 ConnectionError（响应可能已丢）",
        ["tests/test_fault_injection.py", "-k", "network_drop_during_resume_submit"],
    ),
    (
        "重复提交保护（不重复计算）",
        "相同输入二次提交（CAS 命中）",
        ["tests/test_fault_injection.py", "-k", "cache_hit_prevents_duplicate"],
    ),
    (
        "控制器崩溃 → 重启接管",
        "进程被杀（新上下文重建内存态）",
        ["tests/test_crash_recovery.py"],
    ),
    (
        "提交状态不明 → 对账闭环",
        "标记无作业号（sbatch 结果丢失）/ 标记有作业号 / 无标记",
        ["tests/test_recovery_closure.py"],
    ),
]


def _run(argv: list[str]) -> int:
    command = [sys.executable, "-m", "pytest", "-q", *argv]
    return int(subprocess.run(command, cwd=ROOT, check=False).returncode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P2-06 故障注入验收清单")
    parser.add_argument("--list", action="store_true", help="只列场景，不执行")
    parser.add_argument("--pause", action="store_true", help="每个场景后暂停（演示用）")
    args = parser.parse_args(argv)

    if args.list:
        for index, (name, fault, _target) in enumerate(SCENARIOS, 1):
            print(f"{index}. {name}  ← 注入：{fault}")
        return 0

    results: list[tuple[str, str, bool]] = []
    for index, (name, fault, target) in enumerate(SCENARIOS, 1):
        print(f"\n[{index}/{len(SCENARIOS)}] {name}  ← 注入：{fault}")
        passed = _run(target) == 0
        results.append((name, fault, passed))
        print(f"  → {'通过' if passed else '失败'}")
        if args.pause:
            input("  按回车继续……")

    print("\n故障注入清单")
    print("-" * 78)
    for name, fault, passed in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}（{fault}）")
    failed = [item for item in results if not item[2]]
    print("-" * 78)
    print(f"合计 {len(results)} 个场景，通过 {len(results) - len(failed)}，失败 {len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
