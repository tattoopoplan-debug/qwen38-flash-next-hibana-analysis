# Qwen3.8-Flash-Next 单 DGX Spark Ultrafast 部署解读

在单台 NVIDIA DGX Spark（GB10）上用 Hibana 引擎 + 16 补丁把 Qwen3.8-Flash-Next 单流解码从 ~47 tok/s 提到 144+ tok/s（本机实测 186 tok/s）的方案解读与部署记录。

- [Qwen38FlashNext_Hibana_Ultrafast_Analysis.html](Qwen38FlashNext_Hibana_Ultrafast_Analysis.html) — 完整版（内嵌 SVG 架构图/曲线图）
- [Qwen38FlashNext_Hibana_Ultrafast_Analysis.md](Qwen38FlashNext_Hibana_Ultrafast_Analysis.md) — Markdown 版（Mermaid 图）
- [Wiki](../../wiki) — 同内容 wiki 页

上游：[prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast) · [Hibana](https://github.com/sharar-project/hibana)

部署机实测（2026-12-01）：文本 186.1 tok/s、图像 82.0 tok/s，tools/check.py 全过。
