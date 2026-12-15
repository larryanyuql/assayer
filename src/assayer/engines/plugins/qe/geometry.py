"""把**上游弛豫出来的结构**写回 QE 的输入文件（``prepare: [geometry]`` 的程序本体）。

## 为什么需要一段程序

VASP 的几何在**独立文件** ``POSCAR`` 里：上游 ``CONTCAR`` 拷成 ``POSCAR``，下一步
就直接从弛豫构型开跑。QE 不是这样——``pw.x`` 的输入是**一个文本文件**，几何内联在
``ATOMIC_POSITIONS`` / ``CELL_PARAMETERS`` 里，``pseudo_dir`` 那种"引用外部文件"的写法
几何没有。所以对 QE 来说"把上游结构接上来"只能是：**改自己的输入文件**。

P5-01 移植 QE 时漏了这件事，于是 ``structure_optimization`` 的两步在 QE 上是**并行
跑的**（2026-12-04 容器真跑时两个作业的 ``STARTED_AT`` 只差 1 秒），第二步从原始
构型开跑而没有任何提示——正是"能跑但语义不对"的那类缺陷。

## 程序做什么

``pw.x`` 在弛豫结束时会把最终结构打印在输出末尾的 ``Begin final coordinates`` 块里
（``relax`` 只有 ``ATOMIC_POSITIONS``，``vc-relax`` 还会多一个 ``CELL_PARAMETERS``）。
程序从**上游的 ``pw.out``** 里抠出这个块，替换本作业输入文件里同名的两张卡片，
其余内容一字不动（告诉 QE "初始结构是这个"）。

这样做而不是拷贝整个 ``<prefix>.save/`` 目录：``.save`` 是续算用的（电荷密度 +
波函数），``vc-relax`` 换算法类型时 QE 不接受 ``restart_mode='restart'``；而纯几何
重排既通用又便宜。

## 契约（改这里之前先看清）

* ``argv[1]`` = 上游产物（``pw.out``）在本作业目录里的文件名；
* ``argv[2]`` = 要就地改写的 QE 输入（``qe.in``）；
* 找不到 ``Begin final coordinates`` / ``ATOMIC_POSITIONS`` ⇒ **非零退出**
  （平台会把作业停在 4，而不是拿原始构型继续算）；
* 成功时往 stdout 打一行 ``ASSAYER_GEOMETRY_OK cell=<0|1> atoms=<n>``。

程序是**自包含**的（只 import ``sys``/``pathlib``）：它跑在远端作业目录里，
那台机器上不一定装了 assayer。

⚠️ **程序正文只用 ASCII**（注释也写英文）：它是以 ``python3 - <<TAG`` 从**标准输入**
喂给解释器的，而源码的默认编码取决于远端的 locale（``LANG=C`` 时按 ASCII 解）。
正文里出现中文会让远端直接 ``SyntaxError: Non-UTF-8 code`` —— 这个坑 2026-12-04
在本机（中文 Windows，cp936）上先暴露了一次。
"""

from __future__ import annotations

_PROGRAM = r'''import sys
from pathlib import Path

CARDS = (
    'ATOMIC_POSITIONS', 'CELL_PARAMETERS', 'K_POINTS', 'ATOMIC_SPECIES',
    'OCCUPATIONS', 'CONSTRAINTS', 'ATOMIC_VELOCITIES', 'ATOMIC_FORCES', 'HUBBARD',
)


def fail(reason):
    print('ASSAYER_GEOMETRY_FAILED=' + reason, file=sys.stderr)
    sys.exit(1)


def is_card(line):
    """Is this line a QE card header (or a namelist / block delimiter)?"""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped[0] in '&/':
        return True
    head = stripped.split()[0].upper()
    # 'End final coordinates' is a terminator too: otherwise it is read as a data row
    return head in CARDS or head in ('BEGIN', 'END')


def card_block(lines, name):
    """Return the first NAME card: the header plus its data rows."""
    for index, line in enumerate(lines):
        if line.strip().upper().startswith(name):
            block = [line]
            cursor = index + 1
            while cursor < len(lines) and lines[cursor].strip() and not is_card(lines[cursor]):
                block.append(lines[cursor])
                cursor += 1
            return block
    return None


def replace_card(lines, name, block):
    """Replace the whole NAME card in lines; returns (new lines, replaced?)."""
    out = []
    index = 0
    replaced = False
    while index < len(lines):
        if lines[index].strip().upper().startswith(name):
            out.extend(block)
            replaced = True
            index += 1
            while index < len(lines) and lines[index].strip() and not is_card(lines[index]):
                index += 1
            continue
        out.append(lines[index])
        index += 1
    return out, replaced


def normalize(block, name):
    """'NAME (unit)' -> 'NAME unit': QE accepts both, keep this repo's style."""
    if '(' in block[0]:
        unit = block[0].split('(', 1)[1].split(')', 1)[0].strip()
    else:
        unit = block[0].split()[1].strip()
    return [name + ' ' + unit] + block[1:]


if len(sys.argv) < 3:
    fail('usage: program SOURCE INPUT')
source, target = Path(sys.argv[1]), Path(sys.argv[2])
if not source.is_file():
    fail('source-missing:' + str(source))

text = source.read_text(encoding='utf-8', errors='replace')
marker = text.rfind('Begin final coordinates')
if marker < 0:
    fail('no-final-coordinates')
tail = text[marker:].splitlines()

atoms = card_block(tail, 'ATOMIC_POSITIONS')
if atoms is None:
    fail('no-atomic-positions')
cell = card_block(tail, 'CELL_PARAMETERS')

lines = target.read_text(encoding='utf-8').splitlines()
if cell is not None:
    lines, _ = replace_card(lines, 'CELL_PARAMETERS', normalize(cell, 'CELL_PARAMETERS'))
lines, replaced = replace_card(lines, 'ATOMIC_POSITIONS', normalize(atoms, 'ATOMIC_POSITIONS'))
if not replaced:
    fail('target-has-no-atomic-positions')
target.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('ASSAYER_GEOMETRY_OK cell=%d atoms=%d' % (1 if cell is not None else 0, len(atoms) - 1))
'''


def geometry_patch_program() -> str:
    """程序本体（Python 源码），可直接嵌进 ``python3 - SOURCE INPUT <<'TAG'``。"""
    return _PROGRAM
