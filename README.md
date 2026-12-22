# APUS-Reflex4 本地游戏决策服务（Windows 原生 · 常驻 serve）

把 [APUS-Reflex4](https://huggingface.co/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M)（55.5 B 稀疏 MoE，Q4_K_M 33.08 GiB）变成一个 **localhost HTTP 决策服务**：游戏只上报短观察/截图/选项集，拿回一个选项 id。解码器纯 CPU + mmap 的常驻进程（视觉塔在存在 CUDA 或 Vulkan 构建时默认用 GPU，优先 CUDA），不需要 WSL、不需要管理员权限，内存 32 GB 级的机器就能跑。

```
游戏 (GameAdapter / game_client.py)
        │  HTTP 127.0.0.1:8765  (/session/observe, /session/decide, ...)
        ▼
apus_daemon.py ── torch 决策头 + 会话记忆(digest+recent) + RLock 串行
        │  stdio 二进制协议
        ▼
cpp_vision_t.exe serve ── Q4_K_M + mmap + 12 线程 (serve 模式)
```

## 亮点

- **常驻 serve 提速 7–9 倍**：官方 `runtime/portable.py` 每题起新进程约 20–30 s；本仓库的 `serve` 模式让模型/上下文常驻，热页稳态 **2.2–3.0 s/题**（130–203 token 题），`quick.jsonl --depth 3` **8/8** 与官方一致，smoke 输出与官方逐位一致（max diff 0.0）。
- **多步会话前缀快照（默认开启）**：daemon 为每个会话保留一份 batch 对齐的混合状态快照与已算出的 hidden states；新 prompt 复用稳定前缀，只 decode 增量 token。快照点对齐 `APUS_BATCH`（128）的整数倍，所以结果与冷启动全量 prefill **逐位一致**；实测 392/436 token 的会话步骤从 5.85/6.51 s 降到 **4.11/3.08 s**，demo 第 4 步 5.01 s → **2.94 s**。`--no-prefix-cache` 可关闭。
- **为游戏设计的接口**：`scripts/apus_daemon.py` 提供 `/health`、`/warmup`、`/decide`、`/decide/batch` 与有状态会话接口 `/session/observe|decide|state|reset`（服务端维护事实摘要 + 最近事件环，自动记录每步选择）；`scripts/game_client.py` 提供 `DaemonClient`（超时/重试/退避）、`GameAdapter` 协议、停滞守卫、JSONL 步骤日志和内置 demo 小游戏。
- **32 GB 内存也能跑**：模型 33.08 GiB 大于物理内存，靠官方 CPU-only + mmap 懒加载只换入用到的专家页。实测常驻 serve quick 8 题首轮缺页读入 ≈19 GB，第二轮 ≈4 MiB。
- **可调上下文**：`--n-ctx` 支持 256..65536（≈25 KB/token，开到 65536 只多 0.8 GB；长窗口只建议给低频异步「深思」，prefill ≈18 ms/token）。
- **常驻视觉：服务端统一归一化 + GPU 视觉塔默认开启**：带图像的题在同一常驻进程内完成（懒加载并缓存视觉塔 + `mmproj`）。`apus_daemon.py` 默认 **1 帧 / 每帧 360 图像 token / 宽 ≤1280、高 ≤720**，并在存在 `-Cuda` 产物 `.build/build-cuda/bin/cpp_vision_t_cuda.exe` 时优先把视觉塔放到 CUDA GPU，其次用 `-Vulkan` 产物 `.build/build-vulkan/bin/cpp_vision_t_vk.exe`（`--vision-gpu` 默认开，可用 `--no-vision-gpu` 关闭；两者都没有时自动回退 CPU 版 `cpp_vision_t.exe`）。帧数由客户端请求决定（官方视觉输入只允许 1 帧或 6 帧；daemon 默认只接受 1 帧，6 帧需 `--vision-frames 6`），图像 token、尺寸上限与缓存都在服务端：按 32×32 像素 = 1 图像 token 缩放并 32 对齐，直接落在官方处理器网格上（缓存 `.build/vision_frames/`，保留最近 256 张）。客户端只发原始窗口截图。实测原分辨率热态 10.4 / 15.1 s（v01 / v02，CPU 视觉塔），Vulkan 视觉塔热态 8.2 / 13.9 s、512 档 6.0 → 5.5 s（选择一致、概率 ≤1.4pp 漂移）；CUDA 视觉塔首次 `tower_init` 约 16 s（一次性），稳态 encode 0.68 / 1.27 s（同场对照 Vulkan 0.81–1.10 / 1.34 s、CPU 2.69 / 3.59 s），整题仍以 CPU 解码器 prefill 为主；`--vision-max-side 256` 直接生成官方最小网格 352×224（热态 3.9 / 13.4 s）；v01→A、v02→B 不变。离线 `apus_fast.py` 的默认值保持不变（原像素 + CPU，需显式传尺寸/GPU 参数）。
- **只保留主线**：LLM 的 Vulkan/GPU offload、再量化模型（Q2/Q3 系列）、LM Studio、各类探针等实验分支已移出仓库，结论整理在文档里；CUDA/Vulkan 构建仅保留为可选的 GPU 视觉塔。

## 快速开始（Windows 10/11，PowerShell 7 + Git Bash）

```powershell
# 1) 下载官方快照到 apus-reflex4/、建 .build/venv、下载固定版 llama.cpp 源码（含 MinGW 兼容处理）
pwsh -File scripts\setup.ps1

# 2) 构建静态库 mtmd 与 .build/build-static/bin/cpp_vision_t.exe（官方模式 + serve 模式的超集）
#    若 g++/cmake 不在 PATH，将环境变量 APUS_TOOLCHAIN_DIR 设为 MinGW-w64 的 bin 目录
pwsh -File scripts\build.ps1
#    可选 GPU 视觉塔（优先 CUDA）：装 CUDA Toolkit + VS C++ 生成工具 + Ninja 后 pwsh -File scripts\build.ps1 -Cuda（产物 .build/build-cuda/bin/cpp_vision_t_cuda.exe，运行库 DLL 自动复制到同目录）
#    备选 GPU 视觉塔：安装 Vulkan SDK 后 pwsh -File scripts\build.ps1 -Vulkan（产物 .build/build-vulkan/bin/cpp_vision_t_vk.exe）

# 3) 校验官方快照（47 项 OK）
pwsh -File scripts\run_quickstart.ps1 verify

# 4) 跑一次常驻 serve 批量决策（quick 8 题，约 30 s）
$py = '.build\venv\Scripts\python.exe'
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\quick.jsonl --depth 3 --threads 12 --timing

# 5) 起常驻 HTTP 服务 + 跑内置 Demo（另开一个窗口执行客户端）
#    默认视觉：1 帧 / 每帧 360 图像 token / 宽 ≤1280、高 ≤720 / GPU 视觉塔（存在 CUDA 构建优先，其次 Vulkan）
& $py scripts\apus_daemon.py --port 8765 --threads 12 --depth 3 --n-ctx 4096 --max-recent 8 --max-digest 8 --max-state-chars 300
& $py scripts\game_client.py --demo --steps 8 --interval 0 --log logs\demo_run.jsonl

# 6) 真实游戏窗口：列出窗口 → 按进程名/标题/窗口 id 选窗 → 截帧发给 daemon → 按选项执行键鼠动作（Ctrl+F12 急停）
& $py scripts\game_client.py --list-windows
& $py scripts\game_client.py --process-name Game.exe --steps 0 --interval 0 --log logs\game_run.jsonl
#    先空跑看截帧与选项：加 --dry-run；指定窗口：--window-id 0x... 或 --window-title ...；六帧片段：--frames 6（服务端需 --vision-frames 6）
```

依赖：Git for Windows（Git Bash/curl/sha256sum）、Python 3.12 或 uv、MinGW-w64 工具链（g++ + cmake + make）。详见 [docs/WINDOWS-SETUP.md](docs/WINDOWS-SETUP.md)。

### Demo 实测输出（Q4_K_M，12 线程，depth 3）

```
[game] daemon ok: model=APUS-Reflex4-Q4_K_M.gguf n_ctx=4096 warmed=True
[game] step 1: picked [推开大门进入大厅] conf=0.9992 latency=5.01s progress=True snapshot=hall|key=0
[game] step 2: picked [拿起桌上的铜钥匙] conf=0.9983 latency=3.83s progress=True snapshot=hall|key=1
[game] step 3: picked [用铜钥匙打开宝库门] conf=0.9994 latency=4.44s progress=True snapshot=vault|key=1
[game] step 4: picked [拿走宝石] conf=0.999 latency=2.94s progress=False snapshot=vault|key=1
[game] task complete
{"steps": 4, "done": true, "elapsed_s": 16.38}
```

第 4 步命中前缀快照（复用 128 token）；同配置 `--no-prefix-cache` 时第 4 步 5.01 s。

会话接口同样可用：`POST /session/observe` 写事实/事件 → `POST /session/decide` 提问 → 返回 `selected / selected_label / probs / timing_ms / session`。

## 仓库结构

```
.
├─ README.md
├─ LICENSE / NOTICE.md
├─ docs/
│  ├─ ARCHITECTURE.md    # 游戏接入架构：组件、协议、会话记忆、时序、延迟预算、降级、优化路线
│  ├─ WINDOWS-SETUP.md   # 原生 Windows 部署步骤、脚本说明、环境变量、排错
│  ├─ PERFORMANCE.md     # 全部实测：基线/serve、线程与磁盘 I/O、长上下文、量化、视觉、GPU、前缀快照
│  └─ UPSTREAM.md        # 上游来源、固定版本、本仓库改动清单、未发布分支
├─ native/
│  └─ cpp_vision_serve.cpp   # 由官方 runtime/cpp_hidden.cpp 派生：serve（含前缀快照/视觉）+ APUS_NCTX + APUS_BATCH（解码器 CPU；视觉塔在 CUDA/Vulkan 构建下用 GPU，优先 CUDA）
├─ scripts/
│  ├─ setup.ps1          # 下载快照 + venv + llama.cpp 源码（含 MinGW 兼容处理）
│  ├─ build.ps1          # 构建 mtmd 静态库 + 编译 cpp_vision_t.exe（-Cuda / -Vulkan 可选构建 GPU 视觉塔 exe，CUDA 优先）
│  ├─ run_quickstart.ps1 # 调官方 apus-reflex4/quickstart.sh 的包装
│  ├─ apus_fast.py       # 常驻 serve 离线 runner（decide/check）
│  ├─ apus_daemon.py     # 本地 HTTP 决策服务（默认 1 帧 / 360 图像 token / ≤1280×720 / GPU 视觉塔优先）
│  ├─ game_client.py     # 游戏侧薄客户端：--demo + 真实窗口模式（截帧发送、动作映射、Ctrl+F12 急停）
│  ├─ windows_game.py    # 纯 ctypes Windows 工具：窗口查找、GDI 截屏、SendInput 扫键码键鼠、焦点/急停
│  └─ game_actions.json  # 真实窗口模式默认动作表（label ↔ 键鼠动作，可按游戏在 games 下覆盖）
├─ apus-reflex4/         # (gitignored) 官方快照，setup.ps1 下载；勿修改，SHA256SUMS 47 项可校验
├─ .build/               # (gitignored) venv、llama.cpp 源码、build-static/build-vulkan/build-cuda 产物、日志
└─ logs/                 # (gitignored) 步骤日志
```

## 性能速览

| 场景 | 结果 | 耗时 |
|---|---|---|
| 官方 `quick.jsonl --depth 3`（4 线程，逐题新进程） | 8/8 | 233.8 s（≈29 s/题） |
| 常驻 serve，Q4_K_M，12 线程，quick depth 3 | **8/8**，输出与官方等价 | 2.2–3.0 s/题（8 题 24–33 s） |
| 常驻 serve，smoke depth 1 | A（0.982/0.018），逐位一致 | 1.65–1.92 s（热） |
| 视觉（常驻视觉塔，原分辨率） | v01→A、v02→B | 首轮 22.6 / 18.8 s；热态 10.4 / 15.1 s（512 档热态 6.0 / 15.5 s） |
| 视觉 + `--vision-gpu`（CUDA 构建；daemon 默认优先） | v01→A、v02→B | encode 0.68 / 1.27 s（稳态，v01/v02）；塔初始化约 16 s 一次性；整题仍以 CPU 解码器为主（§7） |
| 视觉 + `--vision-gpu`（Vulkan 构建；CUDA 构建不存在时 daemon 默认启用） | v01→A、v02→B | 首轮 21.5 / 17.6 s；热态 8.2 / 13.9 s（512 档 5.5 / 14.1 s） |
| daemon 默认视觉（1 帧 / 360 图像 token / ≤1280×720 / GPU 优先） | v01→A；v02 需 `--vision-frames 6` | 768×480 保持 768×480、360 token；1280×720 缩到 800×448、350 token；与 CPU 路径选择一致 |
| 多步会话前缀快照（depth 1，392 / 436 token） | 与全量逐位一致 | 5.85 / 6.51 s → 4.11 / 3.08 s |
| `--n-ctx` 8192 / 16384 / 32768 针测试 | 全对（0.995–0.998） | 149 / 252 / 623 s（≈18 ms/token） |
| 8 线程 vs 12 线程（Q3R） | — | 慢 20–25% |
| 再量化 Q3R（28.19 GiB） | quick 8/8 | 与 Q4 相当；可选省 4.9 GiB |
| CUDA 部分/混合 offload（8 GB 级，Q4） | quick 8/8（选择一致，概率漂移 ≤~4 pp） | 同场成对复测无稳定收益，quick 慢约 25–40%，不推荐 |
| Vulkan 12 层 offload（Q3R） | — | 热页仅快 13–19%，启动多 8–20 s，不推荐 |

完整数据与结论见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

## 设计取舍与非目标

- **只做「选项打分」决策**：`kind` = `choice` / `noul`(false|true) / `score`，可选 `depth` 1–3；不生成自由文本，不做逐帧调用（2–5 s/次只适合事件驱动的「慢思考」）。
- **快路径短 state**：默认全量 prefill 时决策耗时 ≈ 90–100 模板 token + 1.0–1.4 token/汉字；推荐 `--max-recent 8 --max-digest 8 --max-state-chars 300`，把 prompt 控制在 ~170–400 token（2.8–5.5 s），稳定前缀由前缀快照复用（要求前 128 token 的整数倍公共前缀不变）。长历史交给独立的高 `--n-ctx` 实例做异步深思。
- **单模型串行**：`RLock` 排队；需要并行时另起 daemon 端口（同一 gguf 共享页缓存）。
- **LLM 不用 GPU（8 GB 级显卡）**：显存装不下 33 GiB 权重，瓶颈是每 token ~1.7 GiB 权重带宽；Vulkan 与 CUDA 实测（CUDA 13.5 部分/混合 offload 无稳定收益，quick 反而慢约 25–40%）见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md) §7。视觉塔（0.9 GB）放 GPU：daemon 在存在 `-Cuda` 或 `-Vulkan` 构建时默认启用（优先 CUDA，其次 Vulkan；`--vision-gpu` 默认开），离线 CLI 需显式加 `--vision-gpu`；CUDA 塔稳态 encode 0.68 / 1.27 s（Vulkan 0.81–1.10 / 1.34 s、CPU 2.69 / 3.59 s），塔初始化约 16 s 为一次性开销，非逐位一致。
- **非目标**：Linux/macOS 一键脚本（官方 `quickstart.sh` 原生支持，本仓库只加 Windows 包装）、LLM 的 CUDA/Vulkan offload、再量化工具链、模型训练/微调。
- **视觉配置归属**：帧数由客户端请求决定（`frame_b64` / `frames_b64` 或路径 `frames`；官方只允许 1 或 6 帧，daemon 默认 `--vision-frames 1`，6 帧需显式开启）；**图像 token、尺寸上限与 GPU 由服务端配置**：daemon 默认 `--vision-image-tokens 360`、`--vision-max-width 1280`、`--vision-max-height 720`、`--vision-gpu` 开（实际使用 CUDA 或 Vulkan 构建时生效，否则回退 CPU），`--exe` 不指定时按 `cpp_vision_t_cuda.exe` → `cpp_vision_t_vk.exe` → `cpp_vision_t.exe` 自动选用第一个存在的构建。离线 `apus_fast.py` 默认仍为原像素 + CPU（需显式传 `--vision-image-tokens` / `--vision-max-width` / `--vision-max-height` / `--vision-max-side` / `--vision-gpu`）；只有 2 道官方视觉例题可验证，GPU 视觉塔与 CPU 非逐位一致（选择一致）；CUDA 构建用 MSVC 编译，文本概率与 MinGW 静态版也不逐位一致。

## 许可与致谢

- 本仓库代码（`scripts/`、`native/`、`docs/`）采用 Apache License 2.0，见 [LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md)。
- 模型、官方 runtime 与 GGUF 快照来自 **APUS AI Lab** 的 [`apus-ailab/APUS-Reflex4-GGUF-Q4_K_M`](https://huggingface.co/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M)（Apache-2.0）；`native/cpp_vision_serve.cpp` 派生自其 `runtime/cpp_hidden.cpp`。
- 构建依赖 [llama.cpp](https://github.com/ggml-org/llama.cpp) 固定 commit `ca717f30`（MIT）。版本与改动清单见 [docs/UPSTREAM.md](docs/UPSTREAM.md)。

## English overview

This repository turns **APUS-Reflex4** (Q4_K_M GGUF, 33.08 GiB sparse MoE) into a localhost decision service for games on **native Windows** (no WSL, no admin). The official runtime spawns a fresh `cpp_vision` process per request (~20–30 s); `native/cpp_vision_serve.cpp` adds a persistent `serve` mode (`APUS_NCTX`, `APUS_BATCH`), which with 12 CPU threads and mmap brings steady-state decisions down to **2.2–3.0 s** while keeping `quick.jsonl --depth 3` at 8/8. The daemon keeps a batch-aligned per-session prefix state snapshot so multi-step sessions decode only the new tokens (bit-identical to a full prefill; 392/436-token turns drop from 5.85/6.51 s to 4.11/3.08 s), and image rows run in the same process with a cached vision tower (first request 22.6/18.8 s, warm 10.4/15.1 s; 6.0 s for v01 with `--vision-max-side 512`; an optional `-Cuda` build (preferred) or `-Vulkan` build plus `--vision-gpu` keeps the decoder on CPU and moves the vision tower to the GPU: the CUDA tower needs a one-time ~16 s init and then encodes in 0.68/1.27 s steady-state vs Vulkan 0.81–1.10/1.34 s and CPU 2.69/3.59 s, not bit-identical; Vulkan warm rows 8.2/13.9 s). `scripts/apus_daemon.py` exposes a stateful HTTP API (`/session/observe`, `/session/decide`, `/session/state`, `/session/reset`, plus stateless `/decide`); its vision defaults are **1 frame, 360 image tokens per frame, max 1280×720, and the GPU vision tower when a `-Cuda` or `-Vulkan` build exists (CUDA first, then Vulkan, else CPU)** (frame count is requested by the client, image tokens/size/GPU are server-side). `scripts/game_client.py` is a thin client with a `GameAdapter` contract, stall guard, JSONL step log and a built-in demo, plus a real-window mode that finds a game window, captures its client area, sends base64 frames inline (`frame_b64`/`frames_b64`), maps the chosen option to keyboard/mouse actions from `scripts/game_actions.json`, and stops on Ctrl+F12; `scripts/windows_game.py` implements window lookup, GDI capture and SendInput with ctypes only (no extra dependencies). Setup/build scripts download the official snapshot into `apus-reflex4/` (gitignored, `SHA256SUMS` verified), create `.build/venv` and compile the binaries. Docs: [architecture](docs/ARCHITECTURE.md), [Windows setup](docs/WINDOWS-SETUP.md), [benchmarks](docs/PERFORMANCE.md), [upstream & changes](docs/UPSTREAM.md). License: Apache-2.0.
