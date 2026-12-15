"""远端 POTCAR 拼装脚本的唯一真源（平台适配器共享）。

**为什么不用 shell 的 ``find ... | sort | head -1``**：赝势库的布局是
``<POTCAR_ROOT>/<家族>/<变体>/POTCAR``，同一元素下同时存在
``PAW_LDA/Si_GW/POTCAR`` 与 ``PAW_PBE/Si/POTCAR``。模糊匹配会命中最先排序的那个
（LDA 泛函！），而 **VASP 不会报任何错**——这是最典型的"能跑但全错"。
所以拼装必须是**清单驱动**的精确 ``cat``，且元素顺序严格照清单（与 POSCAR 一致）。

所有平台适配器（本地 / SLURM / PBS / LSF）共用同一段程序：差异只在"怎么把它
嵌进提交脚本"（模板里的 heredoc 程序体 / 封成单行完整命令），避免多处实现漂移。
"""

from __future__ import annotations

#: heredoc 的结束标记（两端必须一致；用不常见的大写串避免与脚本内容冲突）
HEREDOC_TAG = "ASSAYER_POTCAR_ASSEMBLY"


def potcar_assembly_program() -> str:
    """拼装程序本体（Python 源码）。可直接嵌进 ``python3 - <<'TAG'``。

    契约（改这里之前先看清）：

    * 读 ``POTCAR.manifest.json``（由渲染阶段落盘，含 ``potcar_root`` 与逐元素
      ``relative_path``）；
    * 库根优先取环境变量 ``POTCAR_ROOT``，其次取清单里的 ``potcar_root``；
    * 任何缺失都**写 ``POTCAR_MISSING=...`` 与 ``EXIT_CODE=3`` 到 ``.assayer_status``
      后退出 3**——判定逻辑靠这两行区分"没拼出赝势"与"算失败"；
    * 成功时写回 ``POTCAR_SHA256`` 与 ``POTCAR_ORDER``（进 provenance 与判定证据）。
    """
    return "\n".join(
        [
            "import hashlib, json, os, sys",
            "from datetime import datetime, timezone",
            "",
            "STATUS = '.assayer_status'",
            "",
            "",
            "def fail(reason):",
            "    print('POTCAR 拼装失败：' + reason, file=sys.stderr)",
            "    with open(STATUS, 'a', encoding='utf-8') as status:",
            "        status.write('POTCAR_MISSING=' + reason + '\\n')",
            "        status.write('EXIT_CODE=3\\n')",
            # 与 staging/geometry 失败同口径：心跳的终态证据是 EXIT_CODE，而
            # `FINISHED_AT` 是"什么时候结束的"的审计字段。少了它，status/fetch
            # 解析出的 finished_at 是 None，等价物会一直按"还在跑"等待（P1 复核）。
            "        status.write('FINISHED_AT=' + datetime.now(timezone.utc)"
            ".strftime('%Y-%m-%dT%H:%M:%SZ') + '\\n')",
            "    sys.exit(3)",
            "",
            "",
            "manifest_path = 'POTCAR.manifest.json'",
            "if not os.path.exists(manifest_path):",
            "    fail('no-manifest')",
            "with open(manifest_path, encoding='utf-8') as handle:",
            "    manifest = json.load(handle)",
            "entries = manifest.get('entries') or []",
            "if not entries:",
            "    fail('empty-manifest')",
            "root = os.environ.get('POTCAR_ROOT') or (manifest.get('potcar_root') or '')",
            "if not root:",
            "    fail('no-potcar-root')",
            "chunks, missing = [], []",
            "for entry in entries:",
            "    relative = entry.get('relative_path')",
            "    if not relative:",
            "        # ⚠️ 退化路径必须用**变体名**，不能用元素名：清单里的 variant 是 Fe_pv",
            "        # 时，'PAW_PBE/%s/POTCAR' % element 会拼成 PAW_PBE/Fe/POTCAR —— 换了赝势",
            "        # 而 VASP 一声不吭（2026-11-22 在真实作业的 POTCAR 抬头里抓到过）。",
            "        variant = entry.get('variant') or entry.get('element')",
            "        relative = 'PAW_PBE/%s/POTCAR' % variant",
            "    path = os.path.join(root, relative)",
            "    if not os.path.exists(path):",
            "        missing.append('%s(%s)' % (entry['element'], relative))",
            "        continue",
            "    with open(path, encoding='utf-8', errors='replace') as handle:",
            "        chunks.append(handle.read())",
            "if missing:",
            "    fail(','.join(missing))",
            "assembled = ''.join(chunk if chunk.endswith('\\n') else chunk + '\\n' for chunk in chunks)",
            "with open('POTCAR', 'w', encoding='utf-8') as handle:",
            "    handle.write(assembled)",
            "digest = hashlib.sha256(assembled.encode('utf-8')).hexdigest()",
            "with open(STATUS, 'a', encoding='utf-8') as status:",
            "    status.write('POTCAR_SHA256=' + digest + '\\n')",
            "    status.write('POTCAR_ORDER=' + ' '.join(e['element'] for e in entries) + '\\n')",
        ]
    )


def potcar_assembly_command() -> str:
    """把拼装程序包成一条可嵌进 shell 脚本的**完整命令**（单行入口 + heredoc）。"""
    return (
        "if [ ! -s POTCAR ]; then\n"
        f"python3 - <<'{HEREDOC_TAG}'\n"
        f"{potcar_assembly_program()}\n"
        f"{HEREDOC_TAG}\n"
        "fi"
    )
