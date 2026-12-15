"""心跳（``.assayer_status``）的终态判据（2026-11-22 真实算例逼出来的回归）。

提交脚本在作业**开始**时就写 ``STARTED_AT``/``HOST``/``STAGED=…``，结束时才追加
``EXIT_CODE=``。第一版 ``read_heartbeat`` 把"文件存在"当成"作业结束"，于是任何
还在跑的长作业（真实案例：DOS 步）在第一次 ``status --poll`` 就被判 FAILED 并
落终态——而它其实正在算。
"""

from __future__ import annotations

from pathlib import Path

from assayer.cli.common import read_heartbeat

RUNNING = (
    "STARTED_AT=2026-11-22T05:31:26Z\n"
    "HOST=test-host\n"
    "ASSAYER_STEP_ID=Si/dos_projected:dos\n"
    "STAGED=scf:CONTCAR->POSCAR\n"
    "STAGED=scf:CHGCAR->CHGCAR\n"
)
FINISHED = RUNNING + "EXIT_CODE=0\nFINISHED_AT=2026-11-22T05:45:00Z\nELAPSED_SECONDS=800\n"


class _FakeAdapter:
    def __init__(self, text: str) -> None:
        self.text = text

    def fetch_text_files(self, remote_dir: str, files, *, full: bool = False):
        if self.text is None:
            return {}
        return {".assayer_status": self.text}


def test_started_but_unfinished_heartbeat_is_not_terminal(tmp_path: Path):
    content, note = read_heartbeat(_FakeAdapter(RUNNING), str(tmp_path))
    assert content == ""
    assert "EXIT_CODE" in note


def test_finished_heartbeat_is_terminal(tmp_path: Path):
    content, note = read_heartbeat(_FakeAdapter(FINISHED), str(tmp_path))
    assert content == FINISHED
    assert note == ""


def test_missing_heartbeat_is_not_terminal(tmp_path: Path):
    content, note = read_heartbeat(_FakeAdapter(None), str(tmp_path), attempts=1)
    assert content == ""
    assert "仍在运行" in note
