# POTCAR 索引样本（**不含真实 POTCAR**——VASP 许可证约束，见设计文档 §8.2 / 全局判据 5）
#
# 本文件只登记"元素 → 变体 → ENMAX → SHA256"，
# 真实赝势文件从平台配置的 POTCAR_ROOT 读取，绝不入库、不打包、不分发。
#
# 格式与 src/assayer/config/enmax_index.yaml 相同；本样本供测试使用，
# 数值取自该内置近似表（口径见其文件头）。
schema: assayer.enmax_index/1
generated_from: "tests/fixtures/potcar（样本，非真实库）"
elements:
  Si: { enmax: 245, variant: Si, sha256: "0000000000000000000000000000000000000000000000000000000000000001" }
  O:  { enmax: 400, variant: O,  sha256: "0000000000000000000000000000000000000000000000000000000000000002" }
  Fe: { enmax: 268, variant: Fe_pv, sha256: "0000000000000000000000000000000000000000000000000000000000000003" }
