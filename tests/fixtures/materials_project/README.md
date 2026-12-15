# materials_project summary 样本（P4-01）

`summary.json` **不是真实的 Materials Project 导出**：它是按 MP summary 常见键
合成的小样本，用于测试与示例离线可跑：

| 键 | 说明 |
|---|---|
| `material_id` | 一律 `mp-test-0001` … `mp-test-0005`——**故意不用真实 MP ID**，避免让人以为数值来自 MP |
| `formula_pretty` / `chemsys` / `elements` / `nsites` | 与结构自洽 |
| `is_metal` / `band_gap` | 只作为**选配方的提示**，不参与计算参数决定 |
| `structure` | pymatgen `Structure.as_dict()` 形态；结构取自 `tests/fixtures/structures/` 的同源夹具 |
| `mp-test-0004` | **故意不带 `structure`**：summary 导出里常见只导元数据的情形，用来验证"跳过并记录原因" |

顶层形态是 `{"schema": "materials-project/summary", "materials": [...]}`；
`batch` 也接受裸列表（见 `assayer/src/assayer/cli/batch.py::_expand_materials_project`）。

重新生成（在 `assayer/` 目录下，会覆盖本目录的 `summary.json`）：

```powershell
.\.venv\Scripts\python.exe scripts\gen_mp_summary.py
```

> 生成脚本入库（`assayer/scripts/gen_mp_summary.py`），所以样本可复跑；真实 MP 数据
> 受其使用条款约束，不入库。
