1|# Qwen3.8-Flash-Next 单 DGX Spark「Ultrafast」部署解读
2|
3|> 仓库：[prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast)（v1.4.0）· 引擎：Hibana v0.1.0（`d474b74`）+ 16 补丁
4|> 本页基于仓库一手文档（README、docs/optimization-notes.md、compose.yaml、patches）编写；完整 HTML 版（含 SVG 图）：[完整 HTML 版（含 SVG 图）](https://github.com/tattoopoplan-debug/qwen38-flash-next-hibana-analysis/blob/master/Qwen38FlashNext_Hibana_Ultrafast_Analysis.html)
5|> 本机部署机：DGX Spark（GB10 / 121 GiB 统一内存 / driver 580.178.04 / CUDA 13.0），2026-12-01 部署实测通过
6|
7|## 1. 一句话总结
8|
9|在一台 DGX Spark 上，用康奈尔的 GB10 推理引擎 **Hibana** 的 `fast` 档（3-bit 校准专家权重 + MTP 投机解码）作为基座，叠加 16 个自研补丁（蒸馏草稿头、GB10 定制 kernel、CUDA 图内旁路流并行、长上下文引导草稿、重复守卫、图像输入支持），把 Qwen3.8-Flash-Next 的单流解码从典型 vLLM/TensorFold 配方的 **46.6 tok/s 提到 144.1 tok/s（3.1×）**。
10|
11|| 指标（温度 0，thinking 开） | 典型配方 (NVFP4+MTP) | Hibana exact | **本方案 v1.4.0** |
12||---|---:|---:|---:|
13|| 英文散文，单请求 | 46.6 | 45.2 | **144.1** |
14|| 代码，单请求 | 58.3 | 50.7 | **164.2** |
15|| 看图写散文，单请求 | 不支持 | 不支持 | **118.4** |
16|| 4 并发合计 | 97.3 | 96.6 | **337.4** |
17|| 采样（temp 1.0）散文/代码/4并发 | — | — | 109.0 / 123.4 / 208.9 |
18|
19|API 为 OpenAI + Anthropic 双兼容，端口 8888，无鉴权（仅限内网）。与 vLLM 方案用同一个 RadixArk NVFP4 checkpoint（本地 HF 缓存直接复用），迁移成本仅为换端口。
20|
21|## 2. 硬件背景：带宽是唯一瓶颈
22|
23|GB10 的 LPDDR5X 带宽 273 GB/s（可用 ~250）。批大小 1 的解码速度 = 每轮从内存搬运的字节数决定。仓库反推的每轮字节账（fast 档，3-bit 形式）：
24|
25|| 组件 | 每轮 GB |
26||---|---:|
27|| 主干/共享专家/逐层嵌入（W3） | ~2.295 |
28|| 普通前向（每层 10 专家，无投机） | ~3.26 |
29|| 验证轮（每层专家并集 16 / 27 个） | ~3.84 / ~4.90 |
30|| 一次 MTP 草稿步 | ~0.323 |
31|| 完整一轮（8 草稿 + 1 验证） | **6.42–7.48** |
32|
33|速度天花板模型（250 GB/s ÷ 每轮字节 × 每轮净输出 token）：
34|
35|| 场景 | 每轮 GB | 每轮 token | 天花板 tok/s |
36||---|---:|---:|---:|
37|| 无投机 | 3.26 | 1 | ~77 |
38|| 8 草稿中 2 | 6.95 | 3 | ~108 |
39|| 8 草稿中 3 | 6.95 | 4 | **~144** |
40|| 8 草稿中 4 | 6.95 | 5 | ~180 |
41|
42|一轮耗时剖面：草稿 ~10 ms、验证 ~26–30 ms、接受 ~1.6 ms——验证占大头且受专家读取限制。**上下文长度几乎不加字节**（NVFP4 KV 约 0.8 KB/token；稀疏索引器把注意力限 ~2K 位置；GDN 36 层状态定长），长上下文变慢源于接受率下降而非字节。只有三条提速路：每轮留住更多草稿、每轮读更少字节、每轮少浪费 launch 开销（CUDA 图）。
43|
44|## 3. Hibana fast 档：速度大头来自引擎本身
45|
46|Hibana（[sharar-project/hibana](https://github.com/sharar-project/hibana)，Apache-2.0，[论文 arXiv:2611.10469](https://arxiv.org/abs/2611.10469)）的作者消融（累加，Flash-Next 单请求）：
47|
48|| 叠加技术 | 增益 |
49||---|---:|
50|| 基线（无投机） | 27.9 tok/s |
51|| + MTP 投机解码 | +97% |
52|| + 3-bit 校准权重（3.25 bit/权重 vs NVFP4 4.5 bit） | +43% |
53|| + 专家共享（草稿复用验证轮专家集） | +32% |
54|| + 自适应草稿长度 / 2-bit 草稿短名单 / 放宽验证 / cache 优化 | +5% / +3% / +1% / +5% |
55|| **合计** | **119.6 tok/s** |
56|
57|fast 档对原 checkpoint **有损**（GPQA-Diamond 81.8% vs exact 84.8%，p=0.51）。无损需 `PROFILE=exact`（~47 tok/s）。
58|
59|## 4. 十六个补丁的四大主题
60|
61|1. **图像输入（0002/0003）**：上游不加载 Flash-Next 视觉塔。补丁补齐视觉塔+投影器（0.84 GiB）、M-RoPE 位置、缓存隔离，并让图像请求走 MTP 投机 + CUDA 图重放：图像解码 ~36 → ~71 → ~91 → ~101+ tok/s，追平文本。图像仅支持请求内联 base64（≤32 MiB/张、≤100 张/请求）。
62|2. **v1.1 速度栈（0004，默认 TUNING=v1.1）**：蒸馏 MTP 草稿头（1.2 GB，SHA-256 校验，学「3-bit 模型自己会选什么」）；GB10 kernel（HyperConnection 混合、split-K 稀疏注意力、3-bit GEMM）；重复守卫（≥64 token 周期重复或新颖度过低才截断，认识代码围栏/工具调用）；晚段 `</think>` 偏置；草稿词表短名单 DRAFT_VOCAB（英文/代码 +3~10%，**非英文建议设 0**：实测非英文 +23%、英文 -12%）。
63|3. **长上下文（0005）**：>65K token 后草稿注意力 = 最近 14,336 页 + 目标模型第 43 层稀疏注意力选出的 2,048 远端页。250K 解码 74.4 → **100.4** tok/s，100K 89.9 → 101.0。
64|4. **v1.4.0 图内并行（0011–0016）**：CUDA 图内旁路流并行（共享专家‖路由专家、QKV 投影‖稀疏索引器、GDN 投影‖验证卷积），输出逐位一致；temp 0 散文 121.5 → 144.1，4 并发 273.5 → 337.4。健壮性：0006 思考内引用字面 `</think>` 不再截断回答；0009 被打断的 kernel 编译锁自动回收；0010 每请求一行 JSON 性能日志（ttft/prefill/decode tok/s/spec 接受率）。
65|
66|## 5. 最重要的教训：验证宽松度是速度/质量第一杠杆
67|
68|投机解码收益 = 每轮被保留的草稿数。`accept_soft`（采样接受软化）从 0.5 提到 3.0：纸面 +30~55%、所有短答案质量闸门全过——但真实 agentic 长会话思考 25K token 后**无答案收尾**（同一句复读 1582 次）。回放研究（同一请求 ×32K）：
69|
70|| accept_soft | 失败率（无答案无工具） | 解码 tok/s |
71||---|---|---:|
72|| 0（精确） | 1/5 | 65–77 |
73|| **0.5（安全线）** | **0/5** | **90–102** |
74|| 1.0 | 2/10 | 109–131 |
75|| 3.0 | 2/6 | 128–167 |
76|
77|事后加重复守卫也救不回（n-gram 匹配抓不到改述式摇摆；触发时文本已漂移）。v1.4 用 3:2.0 门控重试 2.0 仍 4/5 循环，再次否决。**默认 0.35（v1.1 档）不要上调。** 贪婪侧 `5:4.0` +14.7% 且过闸，作者因未做长 replay 而未设默认，可按请求携带 `{"accept_top_k":5,"accept_margin":4.0}` 尝试。专家预算（每层只读 12 专家）+31% 全场最大但 GSM8K/MBPP 连败被否；DFlash2 草稿器 −13%（探针证明增益在接受规则不在草稿器）。
78|
79|方法论：短答案闸门看不见长思考失败；n=3 重叠区间不下结论（n=6 才见 +26% 真增益）；保留门槛（>3% + 冷启动复测）先定好；优先找可按请求调的旋钮，避免反复重启 186 GB 模型。
80|
81|## 6. 部署架构
82|
83|```mermaid
84|flowchart LR
85|    A[① download 一次性服务<br/>RadixArk checkpoint 135G + 3-bit 副本 51G + 草稿头 1.2G] -->|service_completed_successfully| B[② hibana 常驻服务<br/>host 网络 :8888，OpenAI+Anthropic API]
86|    A --> V1[(HF_CACHE 共享缓存<br/>~/.cache/huggingface)]
87|    A --> V2[(DATA_DIR<br/>~/.cache/hibana-flashnext<br/>w3 副本 + ssd 前缀缓存 100G + kernel JIT 缓存)]
88|    V1 -->|只读| B
89|    V2 --> B
90|    B --> H[healthcheck 每 15s<br/>引擎 503 → 容器退出<br/>RESTART=unless-stopped 拉起 ~70s]
91|```
92|
93|关键环境变量（`.env`，详见 [compose.yaml](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/blob/main/compose.yaml)）：`PROFILE=fast|exact|throughput`、`TUNING=v1.1|v1.1-exact|stock`、`DRAFT_VOCAB`（中文设 0）、`CONTEXT=262144`、`PARALLEL=4`、`SSD/on/100G`（NVMe 前缀缓存，重启后长前缀免重算）、`VISION=1`、`RESTART=unless-stopped`、`HOST_FLOOR_GIB=12`（内存地板，低于一半自停）。Hibana 按空闲内存定 KV 池 → **服务时独占整机**。
94|
95|## 7. 长上下文基线（v1.1/v1.2 同机实测）
96|
97|| 已填充上下文 | 0 | 32K | 64K | 100K | 150K | 200K | 250K |
98||---|---:|---:|---:|---:|---:|---:|---:|
99|| 解码 tok/s | 124.2 | 104.2 | 101.4 | 94.1 | 86.0 | 72.1 | 69.4 |
100|| 解码 tok/s（v1.2+，0005 生效） | — | — | — | 101.0 | — | — | 100.4 |
101|| 首 token（未命中缓存） | 1.0s | 11.1s | 22.5s | 35.2s | 53.5s | 74.7s | 86.6s |
102|
103|解码退化温和；真正成本在未命中 prefill（~3,000–3,400 tok/s）。命中前缀缓存首 token 0.18s。RULER 均分 96.3/94.0/96.4（32K/64K/128K）。
104|
105|## 8. 日常操作
106|
107|```bash
108|git clone https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast
109|cd Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast
110|# .env 建议：HF_CACHE/DATA_DIR 指到大盘；RESTART=unless-stopped；
111|# 国内网络加 HF_ENDPOINT=https://hf-mirror.com（需在 compose.yaml 给 download 服务透传该变量）
112|docker compose up -d --wait          # 首次：镜像构建 ~15min + 下载 ~52G + kernel JIT
113|docker compose logs -f hibana        # 启动进度 + 每请求 JSON 日志
114|python3 tools/check.py               # 自检：thinking/工具/流式/图像/速度
115|docker compose down                  # 停止
116|```
117|
118|```bash
119|curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
120|  "model": "local-ai", "messages": [{"role": "user", "content": "你好"}],
121|  "chat_template_kwargs": {"enable_thinking": false}}'
122|```
123|
124|未显式给 temperature 的聊天请求默认 temp 1.0 / top_p 0.95 / top_k 20。
125|
126|## 9. 已知限制
127|
128|- 独占整机（KV 池按空闲内存定尺寸）；API 无鉴权，留在内网
129|- 非英文流量记得 `DRAFT_VOCAB=0`；回答含字面 `</think>` 可能被丢（#13）
130|- SSD 层恢复图像前缀未验证；高并发图像+图未复测；无 video
131|- v1.1 家族 prefill 略慢于 v1.0（2K：3,434 vs 3,786 tok/s）
132|- 许可证：配方 MIT；Hibana 补丁 Apache-2.0；权重 RadixArk / 草稿头 Qwen Community License 1.0