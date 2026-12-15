# tests/fixtures/elastic —— 弹性张量（OUTCAR `IBRION=6`）的格式样本

| 文件 | 来源 | 覆盖的格式变体 |
|---|---|---|
| `Al_fcc.OUTCAR` | **合成样本**（不是任何一次真实作业的输出） | VASP 6.5 的三块齐全：`TOTAL ELASTIC MODULI (kBar)`、`SYMMETRIZED ELASTIC MODULI (kBar)`、`ELASTIC MODULI IONIC CONTR (kBar)`；两个应力块（`external pressure` 2.61 → 1.37，后者是最终结构） |
| `Scrambled_labels.OUTCAR` | **合成样本** | 列序 `XZ YX ZZ YY XX ZY`、行序 `ZZ YX XX XZ ZY YY`（别名 `XZ`→`ZX`、`YX`→`XY`、`ZY`→`YZ`）；旧版 ionic 块头 `ELASTIC MODULI CONTR FROM IONIC RELAXATION`；只有两块（没有 `SYMMETRIZED`） |

## 为什么是合成的，以及这条教训

两份样本都**不是**真实 VASP 输出：格式按 VASP Wiki 的 OUTCAR 页与真实 OUTCAR
摘录（行首两空格、`Direction` 列标签行、`---` 分隔线、数值按 `%12.3E` 右对齐）
构造，数值是**手写的固定样本**。

> **合成样本只能测"我们自己以为的格式"。** 它证明解析器按我们读懂的规则工作，
> 不能证明 VASP 真的这么打印。真实作业的 OUTCAR 到达后必须补一份真实样本，
> 并逐项核对：块头文字与单位写法、列顺序是否仍为 `XX YY ZZ XY YZ ZX`、
> 数值宽度（是否出现 `********`）、应力块出现几次（`IBRION=6` 每个有限差分
> 位移各印一次，最后一份才对应最终结构）、以及新旧版本 ionic 块头的差异。

样本里**没有 `#` 注释行**：OUTCAR 本身不含注释，往样本里塞注释会让它看起来
像"被手改过的真实文件"。文件来源与"合成"这一事实只写在本 README 里。

## 样本校验

| 断言 | `Al_fcc.OUTCAR` | `Scrambled_labels.OUTCAR` |
|---|---|---|
| 三块齐全 | 是（TOTAL / SYMMETRIZED / IONIC） | 否（TOTAL / IONIC） |
| 对称 | 否：C12=642、C21=643 kBar（C13/C31 同理），用来抓转置错误 | 否：C(XX,XY)=12、C(XY,XX)=17 kBar |
| 非对角分量 | XY/YZ/ZX 都有非零值，抓"只读对角"的实现 | 全部非对角互不相同，抓错位 |
| `external pressure`（kB） | 2.61（初始）→ 1.37（最终） | 无应力块 |

## 重新生成

两份样本由"块头 + `Direction` 行 + 6 行数据 + 分隔线"的固定模板排版生成，
数值见 `tests/test_elastic_parser.py` 里的 `SCRAMBLED_KBAR` 与 `Al_fcc` 断言
（`Al_fcc` 的 kBar 原值在用例里逐格断言）。改样本前先确认：**解析器的哪条判据
依赖它**——只改数值可以，改列宽/块头文字会同时改变"格式假设"，必须同步改测试
与本文件的变体说明。
