# 上游来源与改动说明

## 上游

| 项 | 值 |
|---|---|
| 模型 / 运行时 | APUS-Reflex4（APUS AI Lab），HF 仓库 [`apus-ailab/APUS-Reflex4-GGUF-Q4_K_M`](https://huggingface.co/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M) |
| 原始权重 | [`apus-ailab/APUS-Reflex4-10M`](https://huggingface.co/apus-ailab/APUS-Reflex4-10M/tree/9a7d48843a38a92656bb952a3e4e847f3b6546db)（`runtime/source.json` 记录 runtime revision `a299c0e45c258365cf65106b34643de7afe9a1ed`，base revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`） |
| 上游许可 | Apache License 2.0（全文见 `apus-reflex4/LICENSE`，根目录 `LICENSE` 为同一文本）；第三方声明见 `apus-reflex4/runtime/LICENSE-ms-swift` |
| 上游构建依赖 | llama.cpp 固定 commit `ca717f3052fc52acb9c0849df901ced6dab34150`（tarball SHA-256 `1db4c0cef42bca8aea9f651de239b659bcc0818f881eda4c85259d2a21b40a32`，MIT 许可） |

## 官方快照（`apus-reflex4/`）

- 由 `scripts/setup.ps1` 从 HF 仓库下载的完整快照，共 49 个文件（约 37 GB），**不进 git**（`.gitignore` 已忽略）；`scripts/setup.ps1` 可断点续传、按大小跳过完整文件。
- 内容：`APUS-Reflex4-Q4_K_M.gguf`（35,521,117,024 B）、`mmproj-Reflex4-F16.gguf`（899,282,976 B）、`runtime/`（含 `apus.safetensors`、`readout.safetensors`、`decision.py`、`cpp_hidden.cpp`、`cpp_vision.hpp`、`apus/` 等）、`tokenizer-compat/`、`examples/`、`quickstart.sh`、`README*.md`、`LICENSE`、`SHA256SUMS`、`.gitattributes`。
- 校验：`pwsh -File scripts\run_quickstart.ps1 verify`（即 `apus-reflex4/quickstart.sh verify`，`sha256sum -c SHA256SUMS`）为 47 项 OK、退出码 0。**本仓库不修改快照内任何文件**，包括 `runtime/cpp_hidden.cpp` 与 `SHA256SUMS`。

## 本仓库新增/改动

| 文件 | 说明 |
|---|---|
| `native/cpp_vision_serve.cpp` | 由官方 `runtime/cpp_hidden.cpp` 派生（Apache-2.0）。新增：① `serve` 模式——单进程常驻，stdin 协议以 `[int32 n][int32 op]` 开头，op 0 全量 prefill（可在 `save_at` 存快照）、op 1 恢复快照并 decode 后缀、op 2 保存当前状态、op 3 续 decode、op 4 释放快照、op 5 图像 prefill；decode 操作返回 `n×2048 float32` 最终 mixer hidden states；② 前缀快照基于 `llama_state_seq_get_data/set_data`（attn KV + recurrent state），位置限制为 `APUS_BATCH` 的整数倍，恢复后按相同 batch 网格续 decode，与冷启动全量 prefill 逐位一致；③ op 5 复制官方 `decode_visual` 为 `decode_visual_cached`，首次图像请求懒加载 `mtmd` 视觉塔并常驻（`serve` 增加可选第 6 参数 mmproj）；`APUS_VISION_GPU=1` 时视觉塔使用 GPU（需 `-Cuda` 或 `-Vulkan` 构建，否则走 CPU），`APUS_VISION_TIMING=1` 打印视觉耗时拆分；④ 解码器始终固定在 CPU：`params.devices` 仅 CPU、`n_gpu_layers = 0`、`op_offload = false`、纯 CPU + mmap（CUDA/Vulkan 构建里也如此）；⑤ `APUS_NCTX` 上下文窗口 256..65536（官方上限 4096）、`APUS_BATCH`（默认 128）、Windows `_setmode(..., _O_BINARY)`、stderr `apus_timing` / `apus_serve` 打点。官方 `runtime/cpp_hidden.cpp` 原有逻辑（Overlay 30 个 decision projection、value-head 重排、`vision` / `vision-generate` / `tokenize` / `generate` / `validate` 模式、`cpp_vision.hpp` 视觉流程）保持不变。 |
| `scripts/apus_fast.py` | 离线决策 runner：`HiddenServer` 管理常驻 `cpp_vision_t.exe serve`（op 0/1/2/3/4/5）；文本题与图像题都走常驻进程（图像题在 serve 内用缓存的视觉塔）；`SessionPrefixCache` 实现每会话的 batch 对齐前缀快照与 hidden states 缓存（供 daemon 使用）；`plan_vision_dims` / `cache_vision_frame` / `prepare_vision_row` 按每帧图像 token 预算（32×32 像素网格）、宽高上限与 `--vision-max-side` 生成 32 对齐的官方最终网格并缓存到 `.build/vision_frames/`（按内容 + 参数哈希命名，保留最近 256 张；面积低于官方 `shortest_edge` 时直接生成官方预处理最小网格，如 352×224，避免二次重采样）；`vision_frame_info` 汇总实际帧尺寸与图像 token 数；`default_exe` / `vision_backend` / `is_gpu_exe` / `is_cuda_exe` / `is_vulkan_exe` 供 daemon 自动选择 GPU 构建（CUDA → Vulkan）或回退 CPU；`--vision-gpu` 把 `APUS_VISION_GPU=1` 传给 serve（配合 CUDA/Vulkan 版 exe）；复用官方 `runtime/decision.py` 的 `DecisionRuntime`。离线 CLI 默认仍为原像素 + CPU（`--vision-image-tokens` / `--vision-max-width` / `--vision-max-height` / `--vision-max-side` 默认 0）。默认读取 `./apus-reflex4`（可用 `APUS_REFLEX4_ROOT` 覆盖）。 |
| `scripts/apus_daemon.py` | 本地 HTTP 常驻决策服务（`/health`、`/warmup`、`/decide`、`/decide/batch`、`/session/observe|decide|state|reset`），服务端维护 digest+recent 会话记忆并用 `RLock` 串行化；每会话默认绑定一个前缀快照 slot（`--prefix-cache` 默认开、`--prefix-min`、`--prefix-slots`，reset/过期释放，slot 满时 LRU 淘汰）。默认视觉：`--vision-image-tokens 360`、`--vision-max-width 1280`、`--vision-max-height 720`、`--vision-frames 1`（6 帧需显式）、`--vision-gpu` 默认开且 `--exe` 未指定时自动优先 CUDA 构建 `cpp_vision_t_cuda.exe`，其次 Vulkan 构建 `cpp_vision_t_vk.exe`，否则回退 CPU 版；`/decide` 与 `/session/decide` 支持传输键 `frame_b64` / `frames_b64`（内联 base64 PNG/JPEG，1 或 6 帧，默认最多 1 帧），路径 `frames` 也统一缓存/缩放到 `.build/vision_frames/`；结果带 `vision{frames,frame_sizes,image_tokens,image_tokens_per_frame,gpu}`；`/health` 暴露 `vision_image_tokens / vision_max_width / vision_max_height / vision_frames / vision_max_side / vision_gpu / vision_exe / vision_build`（`vision_build` 为 `cuda` / `vulkan` / `cpu`）。 |
| `scripts/game_client.py` | 游戏侧薄客户端：`DaemonClient`（重试/退避/超时，支持 `frame_b64`/`frames_b64`）、`GameAdapter` 协议、`StallGuard`、JSONL 步骤日志（图像题记录服务端返回的 `vision`）、内置 `--demo` 小游戏；不带 `--demo` 时为真实窗口模式（`WindowGameAdapter`）：按 `--process-name` / `--window-title` / `--window-id` / 前台窗口选窗（`--list-windows` 列出），GDI 截客户区（或 `--capture-method print` / `--capture-region window|monitor`）并内联 base64 发送，`--frames 1|6`，按 `game_actions.json` 的选项 label 映射执行键鼠动作，`--dry-run`、`--start-delay`、Ctrl+F12 急停、`--steps 0` 无限循环。 |
| `scripts/windows_game.py` | 纯 ctypes 的 Windows 辅助模块（零新依赖）：可见窗口枚举与进程名查找、DPI 感知、客户区/窗口/显示器 GDI 截屏（`BitBlt`，可回退 `PrintWindow`）、`SendInput` 键盘扫键码/鼠标相对位移/滚轮/点击、焦点检查与释放、Ctrl+F12 急停热键。 |
| `scripts/game_actions.json` | 真实窗口模式默认动作表：`question` / `state` / `actions`（每个动作一个中文 label + `keys`/`hold_ms`/`mouse`/`click`/`at`/`wheel`/`wait_ms` 等输入字段）与 `games.<profile>` 覆盖，供 `--game <profile>` 选择。 |
| `scripts/setup.ps1` | 下载官方快照 + 建 venv + 下载固定版 llama.cpp 源码并做 MinGW 兼容处理。 |
| `scripts/build.ps1` | 静态构建 llama/mtmd + 编译 `cpp_vision_t.exe`（官方全部模式 + serve/NCTX/BATCH/`_setmode`）；`-Cuda` 额外构建 `.build/build-cuda/bin/cpp_vision_t_cuda.exe`（MSVC + Ninja + `GGML_CUDA=ON` + `ggml-cuda` 静态库 + CUDA 运行库，自动复制 `cudart64_*` / `cublas64_*` / `cublasLt64_*` DLL，供 `--vision-gpu` 的 GPU 视觉塔；解码器仍 CPU）；`-Vulkan` 额外构建 `.build/build-vulkan/bin/cpp_vision_t_vk.exe`（`GGML_VULKAN=ON` + `ggml-vulkan` + `shaderc` + `vulkan-1`，备选 GPU 视觉塔）。 |
| `scripts/run_quickstart.ps1` | 在原生 Windows 上调用官方 `apus-reflex4/quickstart.sh` 的包装脚本。 |
| `docs/` | 架构、Windows 部署、性能实测、本文件。 |

## 为 Windows 原生构建做的兼容处理（不改上游文件）

1. **静态构建**（`-DBUILD_SHARED_LIBS=OFF`）且只构建 `mtmd` 目标：产物为单个静态 exe。
2. **MinGW 头文件兼容**：`scripts/setup.ps1` 在本地 llama.cpp 构建副本中补充缺失的线程节流类型定义（幂等，只作用于 `.build/` 内的源码副本）。
3. **二进制 stdio**：`native/cpp_vision_serve.cpp` 内置 `_setmode(..., _O_BINARY)`；官方 `runtime/cpp_hidden.cpp` 保持原样，`run_quickstart.ps1` 将 `APUS_CPP_HIDDEN` 指向 `cpp_vision_t.exe`。
4. **`PYTHONUTF8=1`**：由脚本/包装器设置，不改官方 Python 代码。
5. **官方 `runtime/` 的模型加载行为**：`cpp_hidden.cpp` 硬编码 `n_gpu_layers = 0`、`LLAMA_LOAD_MODE_MMAP`、lazy 加载；`runtime/cpp_vision.hpp` 硬编码 `params.use_gpu = false`；`runtime/cpp.py` 对非 serve 请求上限 4096 token。这些官方行为本仓库均未改动（官方 `cpp_vision.hpp` 视觉路径仍在 CPU；serve op5 的 GPU 视觉塔是本地副本里的可选开关，需 CUDA 或 Vulkan 构建 + `APUS_VISION_GPU=1`；官方视觉路径受 4096 限制；长上下文只在 serve 路径生效）。

## 未包含的内容（实验分支）

以下内容在开发期验证过但不在主线，未随仓库发布：

- LLM 的 Vulkan / CUDA GPU+CPU 混合 offload 探针与解码器 offload 实验开关（`APUS_LLM_GPU_LAYERS` / `APUS_LLM_CPU_TENSORS`；结论：8 GB 显存不划算，见 [PERFORMANCE.md](PERFORMANCE.md) §7；主线里的 CUDA/Vulkan 构建只用于可选 GPU 视觉塔）
- 再量化派生模型（Q2_K、Q3_K_S、Q3A、Q3R，结论：默认用官方 Q4_K_M，Q3R 可作省 4.9 GiB 的备选）
- 性能探针脚本（磁盘 I/O、长上下文、视觉耗时拆分等不随仓库发布，实测数字已整理进 [PERFORMANCE.md](PERFORMANCE.md)）
