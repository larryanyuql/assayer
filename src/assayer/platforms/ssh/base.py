"""传输后端协议与"远端路径规范化"共用的定义。

为什么需要这一层：两条后端（系统 ``ssh`` 与 ``asyncssh``）在**路径语义**上必须一致，
否则同一个平台配置会因为"用了哪条后端"而把文件放到不同地方——这正是 2026-10-01
踩到的坑：``remote_dir = ~/assayer_runs/...`` 经 SFTP 上传时 ``~`` **不会展开**
（SFTP 是协议，没有 shell 帮你展开波浪号），于是文件落到了字面量目录
``/home/user/~/assayer_runs/...`` 里，而作业脚本在真正的 ``~/assayer_runs`` 下找不到
输入文件、瞬间失败，submit 却报告"上传完成、已提交"。

所以：**凡是带 ``~`` 的远端路径，都先展开成绝对路径再用。**
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RemoteTransport(Protocol):
    """传输后端需要提供的最小接口（两条后端都满足）。"""

    kind: str

    def run(self, remote_command: str, options: Any = None, **kwargs: Any) -> Any: ...

    def upload_files(self, remote_dir: str, files: Any, **kwargs: Any) -> Any: ...

    def download_files(self, remote_dir: str, files: Any, local_dir: Any, **kwargs: Any) -> Any: ...

    def home_dir(self) -> str:
        """远端家目录的**绝对路径**（用于展开 ``~``）。"""
        ...


def expand_remote_path(path: str, home: str) -> str:
    """把 ``~`` / ``~/x`` 展开成家目录下的绝对路径；其余原样返回。

    ``~user/x`` 形式**不支持**（需要查 passwd，超出传输层职责）——遇到就原样返回，
    让远端自己处理（系统 ssh 有 shell 会展开；SFTP 会失败得很明显）。
    """
    if path == "~":
        return home
    if path.startswith("~/"):
        return home.rstrip("/") + "/" + path[2:]
    return path
