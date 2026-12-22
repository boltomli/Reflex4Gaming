# 性能与实测记录

模型：`APUS-Reflex4-Q4_K_M.gguf`（35,521,117,024 字节 = 33.08 GiB），`qwen4exp` 40 层（30 层 SSM/线性注意 + 10 层全注意力）、256 专家 top-8、embd 2048、词表 248320、55.52 B 参数。体积大头：PLE 查找表 14.08 GB（Q5_0）、40 层路由专家 19.5 GB、其余约 2 GB。模型 33 GiB 通常大于机器物理内存，官方设计即 CPU-only + mmap 懒加载（`n_gpu_layers = 0`），只把用到的专家页和 PLE 行换入内存。
下文的 "serve" 均指本仓库 `cpp_vision_t.exe serve` + `scripts/apus_fast.py` / `apus_daemon.py`，Q4_K_M，12 线程，depth 3（除非另注）。

## 1. 官方基线 vs 常驻 serve

| 命令（官方 `runtime/portable.py`，4 线程，每题新进程） | 结果 | 耗时 |
|---|---|---|
| `doctor` | `{"backend":"cpp","layout":"ok"}` | <2 s |
| `generate --prompt "What is 2+2?..."` | `4` | 38.1 s（生成阶段 25.4 s） |
| `check --depth 1`（smoke.jsonl） | A（0.982/0.018） | 43.9 s |
| `decide --input examples/quick.jsonl --depth 1` | 8/8 | 175.8 s（约 20 s/题） |
| `decide --input examples/quick.jsonl --depth 3` | 8/8 | 233.8 s（约 29 s/题），峰值 WS 13.3 GB |
| `decide --input examples/vision.jsonl --depth 3` | v01→A、v02→B | 209.6 s（约 105 s/题），峰值 WS 17.4 GB |

常驻 serve（Q4_K_M，12 线程）：

| 场景 | 结果 | 单次稳态 |
|---|---|---|
| smoke --depth 1 | A（0.982/0.018），与官方逐位一致（max diff 0.0） | 1.65–1.92 s（热）/ 5.6 s 冷启动首请求 |
| quick --depth 3 | 8/8（q01 B / q02 true / q03 false / q04 C / q05 false / q06 2 / q07 1 / q08 A） | 2.2–3.0 s/题；8 题总 24–33 s |
| q01（203 token）重复同 prompt | — | 3.6 s（batch 128）/ 3.2 s（batch 256）；14/16 线程无提升或变差 |
| 决策头 torch（CPU） | — | 0.06 s（depth1）/ 0.12–0.24 s（depth3），不需要 CUDA torch |
| vision --depth 1（常驻视觉塔，原分辨率） | v01→A（0.997）、v02→B（0.981） | 首轮 22.6 / 18.8 s；热态 10.4 / 15.1 s（§6） |
| vision --depth 1 + `--vision-max-side 512` | v01→A（0.997）、v02→B（0.981） | 首轮 17.3 / 19.4 s；热态 6.0 / 15.5 s（§6） |
| vision --depth 1 + `--vision-max-side 256` | v01→A（0.991）、v02→B（0.988） | 首轮 11.3 / 17.5 s；热态 3.9 / 13.4 s |
| vision --depth 1 + `--vision-gpu`（CUDA 构建，优先） | v01→A、v02→B | 塔初始化约 16 s 一次性；稳态 encode 0.68 / 1.27 s（整题仍以 CPU 解码器为主，§7） |
| vision --depth 1 + `--vision-gpu`（Vulkan 构建） | v01→A、v02→B | 首轮 21.5 / 17.6 s；热态 8.2 / 13.9 s（§6） |

**结论：最佳配置 = Q4_K_M + 静态 CPU 构建 + 常驻 serve + 12 线程**，比官方逐题新进程快 7–9 倍，且输出逐位一致。多步会话与图像题进一步受益于前缀状态快照（§8）与常驻视觉进程（§6）；快照与冷启动全量 prefill 逐位一致（按 batch 对齐），视觉塔在存在 CUDA/Vulkan 构建时默认放到 GPU（优先 CUDA，§7，非逐位一致）。

## 2. 时间分解

- torch 决策头：0.06 s（depth1）/ 0.12–0.24 s（depth3），可忽略。
- 逐题新进程时固定开销：模型加载 1.3–1.6 s + overlay 0.6–0.7 s + context 1.0–1.2 s + 退出释放 1.7–3 s ≈ 5–6 s；prefill（smoke 118 token，Q4，12 线程）热页 7.3–7.9 s，冷盘 19–35 s。
- 常驻进程重复同一 prompt 的 prefill 仅 1.9 s；换不同 prompt 2.2–6.0 s —— 主要成本是 mmap 缺页（读新专家页），不是算力。进程常驻后页缓存命中，单次成本骤降。
- 用 `cpp_vision_t.exe serve` 时启动只付一次（`server ready` 0.01–0.5 s，取决于页缓存）；首请求 6–20 s。

## 3. 线程数与磁盘 I/O

口径：`GetProcessIoCounters`（显式 ReadFile 字节）+ `ProcessMemoryInfo.PageFaultCount` × 4 KiB（权重走 mmap，缺页才是真实读入量）。

**单次进程（`hidden` 模式，q01 203 token，Q4_K_M）**

| 线程 | rep1 | rep2 | 显式读 | 读次数 |
|---|---|---|---|---|
| 12 | 28.46 s（冷页缓存） | 7.57 s | 598.7 MiB | 2725 |
| 4 | 11.33 s | 11.84 s | 598.7 MiB | 2725 |

线程数**不影响读入字节**（4/12 线程都是 598.7 MiB / 2725 次），只提高并发缺页的队列深度：12 线程把同样多的 I/O 在 7.6 s 内做完，4 线程要 11.3 s。

**常驻 serve（12 线程，n_ctx 4096，quick 8 题连跑两轮）**

| 轮次 | 每题 mmap 读入（缺页×4K） | 合计 | 总耗时 |
|---|---|---|---|
| 第 1 轮（新进程、全新页） | q01 14625 MiB（含模型/上下文初始化 + 598.6 MiB overlay 显式读）；q02 1559；q03 206；q04 1277；q05 267；q06 604；q07 266；q08 264 MiB | ≈ 19.1 GB | 30.9 s |
| 第 2 轮（同样 8 题，页缓存热） | 每题 ≈ 0.5 MiB | 4.1 MiB | 19.4 s |

- 第 1 轮每题 2.25–6.33 s，第 2 轮 1.96–3.00 s。常驻之后磁盘压力只来自「这道题第一次碰到的页」：同一题重复 ≈ 0 磁盘；新题读它用到的专家页 0.2–1.6 GiB/题；一轮 8 道全新题约 19 GB（一次性）。
- 内存 32 GB < Q4_K_M 的 33.07 GiB 时：Q4 第 1 轮缺页读入 19.1 GB、结束后 WS 18.0 GB，之后新题仍会顶掉旧页（多题库长跑会抖）。Q3A（25.74 GiB）同法两轮：第 1 轮缺页 14.6 GB、WS 13.6 GB、第 2 轮 4.1 MiB。
- 想降低并发缺页对同盘其他任务的冲击可降到 8 线程（代价约 20–25% 延迟）；默认 12 线程更优。

## 4. 长上下文（`APUS_NCTX` / `--n-ctx`）

内存几乎不随上下文涨（混合 SSM/递归状态，≈ 25 KB/token），Q4_K_M，12 线程，启动 + 1-token 请求后 WS：

| n_ctx | 4096 | 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|---|
| WS | 2901 MB | 3001 MB | 3202 MB | 3604 MB | 4407 MB |
| 增量 | — | +100 MB | +201 MB | +402 MB | +803 MB |
| 1-token 首请求 | 1.72 s | 1.64 s | 1.63 s | 1.63 s | 1.94 s |

针测试（把唯一一条「红队补给密码 7741」埋在长 state 中段，问密码，3 选 1，depth 3）：

| n_ctx | token | 结果 | 置信度 | forward | 折合 |
|---|---|---|---|---|---|
| 8192 | 7998 | 正确 7741 | 0.998 | 149.2 s | 18.7 ms/token |
| 16384 | 13992 | 正确 7741 | 0.997 | 251.5 s | 18.0 ms/token |
| 32768 | 31974 | 正确 7741 | 0.995 | 622.8 s | 19.5 ms/token |

准确率在 8k/16k/32k 均不退化，但长 prompt 每次全量 prefill，成本线性 ∝ token（≈ 18 ms/token；多步会话可按 §8 复用 batch 对齐的前缀快照）。因此快路径保持默认 4096，大窗口只用于低频异步深思。`apus_fast.py --n-ctx 8192` 已端到端验证（server stderr 显示 n_ctx=8192，smoke→A）。

## 5. 再量化对比（静态 CPU 常驻 serve，12 线程）

| 模型 | 体积 | quick --depth 3 | 单题耗时（热） | 结论 |
|---|---|---|---|---|
| `APUS-Reflex4-Q4_K_M.gguf`（官方） | 33.08 GiB（5.12 BPW） | **8/8** | 2.2–3.0 s | **推荐默认** |
| `APUS-Reflex4-Q3R.gguf`（自量化） | 28.19 GiB（4.36 BPW，Q3_K_S 配方 + dense Q6_K + PLE/token_embd Q5_0 + output Q6_K） | **8/8**（两轮；q07 1 0.893，q08 A 0.744） | 2.1–2.9 s（serve 两轮 12 线程：第 1 轮 23.5 s / 第 2 轮 20.4 s） | 可选，省 4.9 GiB |
| `APUS-Reflex4-Q3A.gguf`（PLE 仅 Q4_0） | 25.74 GiB（3.98 BPW） | 7/8（q07 选 0） | 2.1–2.8 s | 不推荐 |
| `APUS-Reflex4-Q3_K_S.gguf` | 25.1 GiB（3.88 BPW） | 7/8（q07 选 0） | 3.0–5.8 s | 不推荐 |
| `APUS-Reflex4-Q2_K.gguf` | 23.09 GiB（3.57 BPW） | depth1 仅 5/8 | ~11.5 s（旧测） | 淘汰 |

- 再量化方法（官方 `llama-quantize`，从 Q4_K_M 有损再量化）：Q2_K 用 `--allow-requantize --token-embedding-type Q4_0 --output-tensor-type Q6_K`，耗时 15.8 分钟；Q3R 耗时 482.5 s；Q3A 402.5 s。
- Q3_K 块大小 256，不能用于 128 列的 PLE 表（`per_layer_token_embd` 只能 Q4_0/Q5_0，最低 Q4_0 ≈ 10.73 GiB）；Q3A 与 Q3R 只差 PLE/token_embd 是 Q4_0 还是 Q5_0 → **q07 的瓶颈在 PLE 表的量化位宽**。
- `llama-quantize` 默认 `--max-buffer-size` 8 GiB，在复制同类型大张量（PLE q5_0→q5_0，13.4 GiB，单 slab 8 GiB）时会卡死（单核内核态 100%、0 IO）；加 `--max-buffer-size 1024` 即正常。Q3R 日志里 1 个 fallback 张量 `blk.1.ple_conv1d.weight`（ncols=4 → F16，无害）；视觉题也回归通过（v01→A 0.998、v02→B 0.978）。
- 样本量提醒：quick 只有 8 题，Q3R 只证明与 Q4_K_M 在这些题上一致，不能外推为全面等价。Q3R 文件 30.27 GB > RAM 余量，但两轮 serve 只碰约 14.8 GB 页、WS 13.8 GB，第 2 轮磁盘≈0。

## 6. 视觉题耗时拆分与常驻视觉

Q4_K_M，12 线程，depth 1。图像题在常驻 serve 进程内完成（`serve` 的 op 5）：进程启动时可选传入 `mmproj`，首次图像请求懒加载 `mtmd` 视觉塔并常驻，后续帧复用同一个塔，不再为每题另起子进程。下表的原分辨率/512/256 是离线 `apus_fast.py` 的显式档位；`apus_daemon.py` 默认已启用「每帧 360 图像 token + 宽 ≤1280、高 ≤720」归一化，并在存在 CUDA/Vulkan 构建时默认把视觉塔放到 GPU（优先 CUDA，见本节末尾与 §7）。

`APUS_VISION_TIMING=1` 时 server 日志会拆分输出 `tokenize / encode（mtmd_batch_encode）/ llm（文本 + 图像 token 的 LLM prefill）`。热态实测（同进程内重复请求）：

| 配置 | v01（1 帧 / 360 图像 token / 493 总 token） | v02（6 帧 / 576 图像 token / 729 总 token） |
|---|---|---|
| CPU 原分辨率 | 10.4 s = encode 2.47 s + LLM 7.95 s | 15.1 s = encode 3.12 s + LLM 12.05 s |
| CPU + `--vision-max-side 512` | 6.0 s = encode 1.00 s + LLM 5.0 s | 15.5 s = encode 3.20 s + LLM 12.3 s |
| GPU 视觉塔（`--vision-gpu`，Vulkan 构建） | 8.2 s = encode 0.36 s + LLM 7.83 s | 13.9 s = encode 1.01 s + LLM 12.85 s |
| GPU + `--vision-max-side 512` | 5.5 s = encode 0.38 s + LLM 5.1 s | 14.1 s = encode 0.92 s + LLM 13.2 s |

- 总耗时的大头是 **CPU LLM prefill**（图像 token 360/576 个，约 15–17 ms/token，加上问题/选项/模板的文本 token）；视觉塔热态 encode 在 CPU 上只有 2.5–3.1 s，放到 GPU 后 0.36–1.0 s。
- **首轮 vs 热态**：进程内首次视觉请求还要懒加载视觉塔（约 3–4 s，取决于页缓存）、触发首次 LLM prefill 的缺页，并可能（首次运行）编译 Vulkan shader。原分辨率下首轮：CPU 22.6 / 18.8 s（v01 / v02），GPU 21.5 / 17.6 s；512 档首轮：CPU 17.3 / 19.4 s，GPU 19.7 / 19.0 s。热态指同进程内再次请求的稳态值（±10–20% 波动）。
- 常驻视觉进程相比官方逐题新进程（旧子进程回退 28.5 / 24.3 s）省去子进程的模型/overlay/context 加载和视觉塔重复初始化。
- GPU 视觉塔需要 `scripts/build.ps1 -Cuda`（优先）或 `-Vulkan` 构建，产物 `cpp_vision_t_cuda.exe` / `cpp_vision_t_vk.exe`（daemon 按 CUDA → Vulkan → CPU 自动选用并默认开 `--vision-gpu`；离线 CLI 需显式加 `--vision-gpu` 与 `--exe`）；解码器仍固定在 CPU 上（Vulkan 构建的文本输出与 CPU 构建逐位一致；CUDA 构建用 MSVC 编译，文本概率与 MinGW 静态版不逐位一致，详见 §7）。GPU 视觉塔与 CPU 视觉塔**不是逐位一致**（F16 矩阵乘顺序不同）：Vulkan v01 的 T1 概率 0.99744 → 0.99648、v02 0.98126 → 0.96736，CUDA v01 0.9978、v02 0.9799，选择不变（A / B）；官方只有 2 道视觉例题，按近似结果看待。

### daemon 默认视觉归一化（1 帧 / 360 图像 token / 宽 ≤1280、高 ≤720 / GPU 优先）

官方视觉预处理器（`preprocessor_config.json`：`shortest_edge=65536`、`longest_edge=16777216`、`patch_size=16`、`merge_size=2`）按 32×32 像素网格计图像 token（32 像素对齐，最小 65536 像素、最大 16777216 像素）。`apus_daemon.py` 默认 `--vision-image-tokens 360`、`--vision-max-width 1280`、`--vision-max-height 720`、`--vision-gpu` 开、`--vision-frames 1`：

- 客户端只发窗口原始截图（`frame_b64`/`frames_b64` 内联 base64 PNG/JPEG，或路径 `frames`）；服务端按 token 预算与宽高上限等比缩放（不放大，官方最小网格除外）、32 对齐并直接生成官方最终网格，处理器不再二次缩放。
- 缓存到 `.build/vision_frames/`，按「内容哈希 + 尺寸参数」命名，同一帧/同样参数直接命中；保留最近 256 张（按 mtime 清理）。不写入官方 `apus-reflex4/`。
- 默认参数下的网格映射（宽×高 / 每帧图像 token）：

| 输入尺寸 | 默认输出 | 图像 token |
|---|---|---|
| 1920×1080 / 2560×1440 / 1280×720 / 1600×900 | 800×448 | 350 |
| 3440×1440 | 928×384 | 348 |
| 1024×768 | 704×512 | 352 |
| 1920×1200 | 768×480 | 360 |
| 768×480（官方 v01 帧） | 768×480（不缩放） | 360 |
| 800×600 | 704×512 | 352 |
| 640×480 | 640×480 | 300 |
| 384×256（官方 v02 帧） | 384×256（不缩放） | 96 |
| 400×300 | 384×288 | 108 |
| 320×240 | 320×256（32 对齐） | 80 |

- 官方 v01 在默认参数下网格不变（768×480、360 图像 token、493 总 token）；v02 是 6 帧，daemon 默认 `--vision-frames 1` 会拒绝，需显式 `--vision-frames 6`，每帧 384×256（6×96=576 图像 token）不变。真实窗口截图（如 936×540 客户区）默认输出 800×448、350 图像 token，实测服务端日志 `encode: copying image 1/1 to input buffer (nx=800, ny=448)`、`output embedding shape [2048, 350, 1]`、返回 `vision: {frames:1, frame_sizes:[[800,448]], image_tokens:350, gpu:true}`。
- 帧数由客户端请求决定（官方只允许 1 或 6 帧）；`--vision-frames 1` 之外的情况需显式放宽。降帧不可行（官方只允许 1 或 6 帧）。

### 降分辨率（`--vision-max-side N`；离线 CLI 默认 0，daemon 中为额外最长边上限）

帧按最长边缩到 N 并保持宽高比，尺寸对齐到 32 的倍数，缓存到 `.build/vision_frames/`（按内容 + 参数哈希命名）。官方视觉预处理器会把 32 对齐但面积不足 65536 的帧向上放大到最小网格（如 256×160 → 352×224）；本实现直接按该规则生成最终帧，使处理器不再二次缩放（下为 CPU 塔，forward 首轮 → 热态）：

| `--vision-max-side` | v01 帧 / 图像 token / 总 token | v01 结果 / forward | v02 帧 / 图像 token / 总 token | v02 结果 / forward |
|---|---|---|---|---|
| 0（原始） | 768×480 / 360 / 493 | A（0.997）/ 22.6 → 10.4 s | 384×256 / 96×6 / 729 | B（0.981）/ 18.8 → 15.1 s |
| 512 | 512×320 / 160 / 293 | A（0.997）/ 17.3 → 6.0 s | 384×256（不变）/ 576 / 729 | B（0.981）/ 19.4 → 15.5 s |
| 256 | 直接生成 352×224 / 77 / 210（官方最小网格） | A（0.991）/ 11.3 → 3.9 s | 直接生成 352×224 / 77×6 / 615 | B（0.988）/ 17.5 → 13.4 s |

- 512 档只影响大于 512 的截图（例如 1920×1080 会缩到 512×288，约 144 视觉 token），小图保持原像素不变；两题选择与默认档一致。
- 256 档及更低档位直接生成官方最小网格（实际帧 352×224，可能大于 N——这是官方 `shortest_edge=65536` 下限，不是参数失效）：token 数与“先缩到 256×160 再被放大”相同，但只有一次重采样；实测 `--vision-max-side 352` 与新 256 路径输出逐位相同（v01 T1 0.99120）。256 档对 v02 也生效（图像 token 576 → 462），继续调小不再省 token。
- 离线 `apus_fast.py` 默认 0 保持官方像素流程（可用 `--vision-image-tokens` / `--vision-max-width` / `--vision-max-height` / `--vision-max-side` 任一显式启用缩放）；`apus_daemon.py` 默认按上面 360 token / ≤1280×720 归一化，`--vision-max-side` 是在此之上的额外上限（默认 0）。降帧不可行（官方视觉输入只允许 1 帧或 6 帧）。
- 注意官方 `runtime/cpp.py` 对非 serve 的视觉请求有 4096 token 上限，与 `--n-ctx` 无关；serve 的 op 5 不受此限。

## 7. GPU / Vulkan / CUDA（LLM offload 不推荐：Vulkan/CUDA 均已实测；视觉塔默认 GPU，可回退 CPU）

**Vulkan 部分 offload（已实测，结论：不做）**

- llama.cpp 默认 `opts.op_offload = true` 会把 CPU 层小算子搬到 Vulkan 再拷回：纯 CPU 都比静态版慢一倍（25.3 s vs 11.75 s）。
- 显存 7.2 GB 可用：Q4 `NGL=12`（11 层 + output 5933 MiB + overlay ~730 MB + compute 126 MiB）刚好装下，`NGL=16` 失败；需 `GGML_VK_VISIBLE_DEVICES=1` 选独显。
- 重复同一 smoke prompt：NGL=0 1.92 s/请求 vs NGL=12 1.65–1.76 s（约 10%）。真实 `quick.jsonl --depth 3`：启动 24.3 s（模型加载 20.8 s，日志 `codegen: on (shaderc)` 运行时生成/编译 shader），8 题总 94.6 s，远慢于静态 CPU 常驻的 32.6 s，8/8 正确。
- Q3R 12 层真实 token（`NGL=12`≈6 GB）：加载+1tok 9.47 s（另一次 22.1 s）vs CPU 1.73–1.77 s；118 tok 3366/1509 vs 3264/1815 ms；203 tok 3099/2726 vs 3431/3136 ms；460 tok 6374/5682 vs 7098/7014 ms（热页仅快 13–19%；新长度需现场编译管线，合成 400-token 首次 15.9 s）。
- 原因：显存只放得下 12/41 层，CPU 侧仍剩约 27 GiB > 可用内存，页缓存依旧抖动；权重留 RAM 经 PCIe x8（有效 ~10–14 GB/s）喂 GPU 远慢于双通道 DDR5（~90 GB/s）；MoE 128-token batch 激活几乎全部专家（≈28 GiB），每批光搬运就 ~2 s+；瓶颈是缺页而非算力。

**CUDA 实测（CUDA 13.5 + 8 GB 级独显 sm_89，同一 llama.cpp pin）**

环境与构建：CUDA Toolkit 13.5（nvcc 13.5.79）+ MSVC 2022 + Ninja，在 `.build/build-cuda` 以 `GGML_CUDA=ON`、`CMAKE_CUDA_ARCHITECTURES=native`（本机解析为 sm_89）编译静态库，并用 MSVC 链接 `native/cpp_vision_serve.cpp`（已接入为 `scripts/build.ps1 -Cuda`，产物 `.build/build-cuda/bin/cpp_vision_t_cuda.exe`；脚本自动把 `cudart64_*`、`cublas64_*`、`cublasLt64_*` DLL 复制到 exe 同目录）。显卡可用显存约 7.1 GB。下表为同场对照（12 线程、热页缓存；离线 `apus_fast.py` 全量 prefill）；解码器 offload 几行来自带实验开关 `APUS_LLM_GPU_LAYERS` / `APUS_LLM_CPU_TENSORS` 的实验产物，该开关不进仓库，只用于得出“解码器保持 CPU”的结论。

- 文本题（解码器固定 CPU，仅换成 CUDA 构建）：smoke depth 1 → A，概率 0.9865 / 0.0135，与 CPU 静态版（0.9820 / 0.0180）不逐位一致（MSVC 与 MinGW 生成的 CPU 后端代码不同）；同一 118-token prompt 连跑 4 次热态 2.43–2.55 s/次（CPU 静态版同场 1.77–2.26 s，机器状态波动明显）。观察：CUDA 构建进程 `model_loaded` 多次为 10–25 s，而 CPU/Vulkan 版同场 0.4–0.5 s（推测含 CUDA 初始化/模块加载，未单独隔离；33 GiB 模型 / 31 GB 内存下页缓存也可能有影响）。
- 视觉塔（depth 1，`APUS_VISION_TIMING=1`）：

| 视觉塔 | `tower_init` | v01 encode（1 帧） | v02 encode（6 帧） | 选择 |
|---|---|---|---|---|
| CPU（静态版） | 2.7 s | 2.69 s | 3.59 s | v01→A、v02→B |
| Vulkan（`-Vulkan` 构建） | 3.8–4.0 s | 0.81–1.10 s | 1.34 s | v01→A、v02→B |
| CUDA | 16.5–16.8 s | 0.68 s | 1.27 s | v01→A、v02→B |

  CUDA 塔每次请求的 encode 比 Vulkan 快 0.07–0.4 s（v01 1 帧 0.68 vs 0.81–1.10 s；v02 6 帧 1.27 vs 1.34 s），但进程内首次 `tower_init` 慢约 12.5 s（约 16.5 s vs 3.8–4.0 s）；整题耗时仍以 CPU 解码器 prefill 为主（同场 llm 12–23 s），塔的节省只占整题约 1–2%。由于加载是一次性的、稳态 encode 最快，正式接入后 daemon 默认优先使用 CUDA 构建（`vision_build:"cuda"`），没有 CUDA 构建再退回 Vulkan，最后回退 CPU。视觉题概率与 CPU/Vulkan 不逐位一致（v01 0.9978 / 0.9975 / 0.9980；v02 0.9774 / 0.9679 / 0.9799），选择一致。
- 解码器 offload（8 GB 显存，depth 1 文本 / depth 3 文本；smoke = 118-token 同一 prompt 连跑 4 次取后 3 次；quick = 8 题 depth 3 除首题外的 7 道合计，避免把模型加载算进去）：

| 配置 | CUDA 模型缓冲 | smoke 热态（x3） | quick 后 7 题合计 | 正确性 |
|---|---|---|---|---|
| CPU 静态（现默认） | 0 | 1.77–2.26 s | 19.4–19.8 s | 8/8，逐位基线 |
| CUDA 构建，解码器 CPU | 0 | 2.43–2.55 s | — | 选 A；概率偏差约 0.45 pp |
| CUDA 按层 offload NGL=12（11 层 + output） | 5933 MiB | 2.09–2.39 s | — | 选 A；图切分 52 段，无收益 |
| CUDA 混合：非专家 + output 在 GPU，末 8 层专家在 GPU，其余 32 层专家与 PLE 留在 CPU（mmap） | 5416 MiB | 1.26–1.93 s | 24.5–26.9 s | quick depth 3 8/8（选择一致；概率漂移最大约 4 pp（q01/q08），其余 ≤~1 pp） |
| 同上但末 10 层专家在 GPU | 6346 MiB | 1.73–1.98 s | — | 逼近 7.1 GB 可用显存，反而更慢 |

  只把非专家 + output（1564 MiB）放上 GPU 时 smoke 热态 1.52–1.81 s；再加末 8 层专家后 1.26–1.93 s。紧挨着的成对复测里 CPU 静态 1.77–1.80 s、混合 1.66–1.93 s，差异落在机器波动内——同一短 prompt 也没有稳定加速；而 quick 的不同长度新 prompt（130–203 token，多 batch）稳定慢约 25–40%（19.4–19.8 s → 24.5–26.9 s），首个请求还要额外承担 15–25 s 模型加载与 CUDA 初始化。
- 原因：Q4_K_M 33.07 GiB 远大于 8 GB 显存，能常驻的只有 dense 1.14 + output/token_embd 0.66 + 至多约 8 层专家（约 4 GB）；每层仍要在 GPU（attention/SSM/shared）与 CPU（路由专家）之间切换（图切分 52–120 段），且 128-token 批次几乎激活全部 256 个专家，瓶颈是主机内存/页缓存带宽而非算力。**8 GB 级显卡上 CUDA 解码器不带来稳定收益，默认保持 CPU 解码器；视觉塔默认 GPU（优先 CUDA 构建，其次 Vulkan，再回退 CPU）**；CUDA 只在大显存（≥24–32 GB）时有意义，下表仍为按权重构成与带宽的估算。

Q4_K_M 33.07 GiB 构成：PLE 13.11 / exps 18.16 / dense 1.14 / output 0.39 / token_embd 0.27 GiB；每 token 活跃权重 ≈ dense 1.14 + top-8/256 专家 0.57 ≈ **1.70 GiB**（Q3R ≈ 1.86 GiB）。按活跃权重 1.70 GiB/token ÷ 17 ms ≈ 105 GB/s 折算，已与双通道 DDR5 理论带宽（~90 GB/s）同量级——CPU 侧基本是带宽墙。

**大显存预估（未实测）**

| 显存 | 可驻留 | 预期单题（现 2.2–3.0 s） | 说明 |
|---|---|---|---|
| 8 GB | ~6 GiB：11 层+output | 1.8–2.7 s（+10–25%） | 已实测（CUDA）：无稳定收益，quick 反而更慢，不推荐 |
| 16 GB | PLE(Q4_0 10.7)+dense+output ≈ 12.3 GiB（Q3A） | ~1.3–2.3 s（1.3–2×） | 专家仍在 CPU，跨层调度 |
| 24 GB | Q3A/Q3R 还差 1.5–3.5 GiB 放不全 | 1.0–1.8 s（1.5–3×） | 3090/4090 带宽 ~0.9–1.0 TB/s |
| 32 GB（~1.8 TB/s 消费级卡） | Q3R/Q3A/Q3_K_S 全量 | 0.6–1.2 s（2–4×） | 理想屋顶线 1.9 GiB/token ÷ 1.5 TB/s ≈ 1.3 ms/token（偏乐观）；启动读 28 GiB≈6 s 后磁盘=0；省 ~28 GiB 内存页缓存 |
| 48 GB+ | Q4_K_M 33 GiB 全量 | 0.5–1.0 s（3–5×） | 固定开销（决策头 0.06–0.24 s + 调度/overlay）成下限 |

**视觉塔上 GPU（`-Cuda` 优先，`-Vulkan` 备选，可回退 CPU）**

- 选择顺序：`apus_daemon.py` 的 `--vision-gpu` 默认开启，`--exe` 未指定时按 `.build/build-cuda/bin/cpp_vision_t_cuda.exe` → `.build/build-vulkan/bin/cpp_vision_t_vk.exe` → `.build/build-static/bin/cpp_vision_t.exe` 选用第一个存在的构建；`/health` 的 `vision_build` 为 `cuda` / `vulkan` / `cpu`，只有 CPU 构建时 `vision_gpu:false`。离线 `apus_fast.py` 仍需显式加 `--vision-gpu` 与 `--exe`。
- 构建（CUDA，优先）：`pwsh -File scripts\build.ps1 -Cuda`（需要 CUDA Toolkit + Visual Studio C++ 生成工具 + Ninja；自动从 `CUDA_PATH` / 默认安装目录、`vswhere` 与 VS 自带 Ninja 查找，可用 `-CudaPath` / `-CudaArch` 覆盖，`-CudaArch` 默认 `native`、本机解析为 sm_89）。脚本在 `.build/build-cuda` 以 `GGML_CUDA=ON`、`GGML_VULKAN=OFF` 配置并用 Ninja 构建 `mtmd` 静态库（日志 `.build/build-libs-cuda.log`），再用 MSVC `cl /MD` 链接生成 `.build/build-cuda/bin/cpp_vision_t_cuda.exe`（72.2 MB；日志 `.build/build-serve-cuda.log`），并把 `cudart64_*`、`cublas64_*`、`cublasLt64_*` 运行库 DLL 复制到 exe 同目录；`-SkipLibs` 只重链 exe。首次全量编译 ggml-cuda 的 232 个 `.cu` 文件较久（20+ 分钟），之后为增量。
- 构建（Vulkan，备选）：`pwsh -File scripts\build.ps1 -Vulkan`（需要 Vulkan SDK；cmake 打开 `GGML_VULKAN=ON`，链接 `ggml-vulkan` + 运行时 shader 编译库 `shaderc` + `vulkan-1`），产物 `.build/build-vulkan/bin/cpp_vision_t_vk.exe`（28.7 MB；CPU 版 13.4 MB）；`-SkipLibs` 只重编 exe。
- 运行：`cpp_vision_t_cuda.exe` 或 `cpp_vision_t_vk.exe` 配合 `--vision-gpu`（底层设 `APUS_VISION_GPU=1`）。`mtmd` 自动选择 GPU 设备（CUDA 或第一个 GPU 类型 Vulkan 设备，独显优先），无需额外环境变量；CPU 版 exe 忽略该开关（mtmd 自动回退 CPU）。
- 只加速视觉塔：`mmproj` 塔（899 MB F16）常驻显存；解码器始终钉在 CPU（`params.devices` 仅 CPU + `n_gpu_layers=0` + `op_offload=false`，CUDA 构建日志同为 `offloaded 0/41 layers to GPU`）。Vulkan 构建跑文本题与 CPU 构建输出逐位一致（smoke depth 1 概率 0.98196363 / 0.01803637；quick depth 3 的 8 行 JSON 输出逐字节一致、8/8），仅进程启动多约 0.5 s；CUDA 构建用 MSVC + CUDA 工具链编译，文本概率与 MinGW 静态版不逐位一致（smoke depth 1：0.9865 / 0.0135 vs 0.9820 / 0.0180），且进程 `model_loaded` 观察到 10–25 s（推测含 CUDA 初始化/模块加载，未单独隔离；属一次性加载开销）。
- Vulkan 收益（depth 1，12 线程，热态）：视觉塔 encode v01 2.47 → 0.36 s、v02 3.12 → 1.01 s；整题 10.4 → 8.2 s（v01，−21%）、15.1 → 13.9 s（v02，−8%）；512 档 6.0 → 5.5 s / 15.5 → 14.1 s。首轮请求因懒加载塔（0.8–3.8 s）与冷页，耗时与 CPU 相近（21.5 / 17.6 s）；最首次运行时（Vulkan shader 管线尚未缓存）首个视觉请求最慢观测到 op5 29.5 s，之后进程首请求稳定在 19–21 s（推测与运行时 shader 编译/驱动缓存有关，未单独隔离）。
- CUDA 收益与代价：稳态 encode v01 0.68 s / v02 1.27 s（同场 Vulkan 0.81–1.10 / 1.34 s，CPU 2.69 / 3.59 s）；进程内首次 `tower_init` 约 16 s（一次性，Vulkan 3.8–4.0 s、CPU 2.7 s）。整题仍以 CPU 解码器 prefill 为主，塔的收益主要是稳态 encode 更快、为更快显卡留余量。
- 代价与限制：视觉塔输出与 CPU 塔不逐位一致（选择一致：v01→A、v02→B；Vulkan T1 概率差 0.001–0.014，CUDA v01 0.9978 / v02 0.9799，官方仅 2 道视觉例题）；显存占用约 0.9 GB + 计算缓冲，CPU 侧少占约 0.9 GB 页缓存；CUDA 构建需要 CUDA Toolkit + MSVC + Ninja，Vulkan 构建需要 Vulkan SDK。默认构建（`build.ps1` 不加 `-Cuda` / `-Vulkan`）仍是纯 CPU 版，daemon 自动回退 CPU 视觉塔。


## 8. 多步会话：前缀状态快照（已实现）

- `DecisionRuntime.predict` 需要 `states[-1]`、候选 span 的 hidden states，depth>1 时还需要整段 `states` 作 evidence（300 token ≈ 2.4 MB FP32）。
- 混合 memory（attn KV + SSM 递归）**不支持长回滚**，但 `llama_state_seq_get_data/set_data` 可以序列化/恢复整段状态（attn KV + recurrent cells）。
- serve 协议扩展为多操作：op0 全量 prefill（可在 `save_at` 保存快照）、op1 恢复快照并只 decode 后缀、op2 保存当前状态、op3 从当前状态继续 decode、op4 释放快照。
- **对齐约束**：快照恢复本身逐位精确（restore vs split 差 0.0），但该混合模型对 prefill 的 batch 切分敏感——不同 batch 边界（如 45/83/13 vs 128/13）会让 hidden states 出现明显浮点差异（余弦 ≈0.97，概率变化可达 0.05），即使状态完全一致。因此快照点限制在 `APUS_BATCH`（默认 128）的整数倍：只在 batch 边界保存，恢复后按同一 batch 网格继续 decode，整条链路与冷启动全量 prefill 逐位一致。
- daemon 每会话缓存：`prev_ids`（上次完整 prompt token）、`snap_pos`（快照位置，128 的倍数）、`prefix_rows`（[0, snap_pos) 的 hidden states，约 8 KB/token）。新 prompt 与 `prev_ids` 求最长公共前缀 B：
  - `B ≥ snap_pos` 且 `snap_pos > 0`：恢复快照 → decode `[snap_pos, aligned]`（aligned 为 ≤B 的最大 128 倍数；若 aligned == snap_pos 则只恢复）→ 保存新快照 → decode `[aligned, n)`（新问题/选项及未对齐的公共部分）；
  - 否则全量 prefill，并在 ≤B 的最大 128 倍数处保存快照（若该位置 ≥ `--prefix-min`）；
  - 会话 reset/过期释放 slot；默认 `--prefix-slots 8`，slot 满时淘汰最久未更新的会话快照（每个快照约 69–73 MB，8 个 slot 上限约 0.55 GB）；`--no-prefix-cache` 可关闭。
- **实测（depth 1，循序追加状态的会话）**：

| prompt token | 无快照 | 快照缓存 | 说明 |
|---|---|---|---|
| 304 | 6.55 s | 6.71 s（首次全量） | 无快照可恢复 |
| 348 | 5.16 s | 5.43 s（全量 + 存 128 快照） | 首次保存快照 |
| 392 | 5.85 s | 4.11 s（复用 256，decode 136） | 恢复 128 + 续 decode |
| 436 | 6.51 s | 3.08 s（复用 256，decode 180） | 只恢复 + 续 decode（恢复 7 ms） |

  选择结果与无快照一致；合成对照序列上 hidden states `max_abs = 0.0`、概率差 `0.0`。demo（depth 3，`--max-recent 8 --max-digest 8 --max-state-chars 300`）第 4 步命中前缀快照（复用 128 token）：5.01 s → 2.94 s。
- **边界**：前缀快照要求 prompt 前缀稳定。state 追加增长（digest/recent 未回绕）时效果最好；`recent` 环形缓冲回绕或触发 `max_state_chars` 截断时，变化点之前的公共前缀只剩模板 + digest（通常 <128 token），缓存自动回退到全量 prefill（仍正确，只是没有加速）。想让回绕后仍复用，可让 digest 保持 ≥ ~120 字的稳定事实（约 80–100 token）。
