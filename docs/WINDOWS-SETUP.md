# 在原生 Windows 上部署与运行

目标：不装 WSL、不用管理员权限，在 Windows 10/11 x64 上用 PowerShell + Git Bash 跑起常驻决策服务。

## 1. 硬件与系统

| 项 | 要求 / 建议 |
|---|---|
| 内存 | **32 GB 推荐**（模型 33.08 GiB 大于物理内存也能跑：mmap 懒加载只换入用到的专家页；内存越大页缓存越稳） |
| 磁盘 | NVMe SSD，预留 ~40 GB 给官方快照（已含 Q4_K_M + mmproj），另留 ~5 GB 给构建产物 |
| CPU | 8 核及以上（建议 12 线程；8 线程可用但慢 20–25%；线程数不必超过物理核数太多） |
| GPU | 可选：支持 CUDA 或 Vulkan 的独立显卡（仅用于可选的 GPU 视觉塔：CUDA 构建优先，其次 Vulkan；LLM 始终用 CPU，见 [PERFORMANCE.md](PERFORMANCE.md) §7） |
| 系统 | Windows 10/11 x64，PowerShell 7（`pwsh`）与 Git Bash（`bash`），普通用户即可 |

## 2. 需要安装的工具

- **Git for Windows**（提供 `bash` 与 `curl`；`quickstart.sh verify` 需要 `sha256sum`/`shasum`）
- **Python 3.12** 或 [uv](https://docs.astral.sh/uv/)（`uv` 可自动拉 3.12 并建 venv）
- **MinGW-w64 工具链**：`g++`（C++17）、`cmake`、`make`（或用 `mingw32-make`）。把 g++/cmake 所在目录加入 PATH，或构建时设 `APUS_TOOLCHAIN_DIR`
- 可选（GPU 视觉塔，优先 CUDA）：CUDA Toolkit（提供 `nvcc` 与运行库）、Visual Studio 2022 的「使用 C++ 的桌面开发」（MSVC）与 Ninja；自动从 `CUDA_PATH` / 默认安装目录、`vswhere` 与 VS 自带 Ninja 查找，也可传 `-CudaPath` / `-CudaArch`（默认 `native`，本机解析为 sm_89）
- 可选（GPU 视觉塔，备选 Vulkan）：Vulkan SDK（提供头文件/库与 shader 工具）；设置 `VULKAN_SDK`，或构建时传 `-VulkanSdk`
- 可选：`sha256sum`（Git Bash 自带）

安装方式不限（MSYS2、w64devkit 或其他 MinGW-w64 发行版），只要 `g++`、`cmake`、`make` 可用即可。

## 3. 三步跑起来

以下命令均在仓库根目录执行（PowerShell）：

```powershell
# 1) 下载官方快照到 apus-reflex4/ + 建 .build/venv + 下载固定版 llama.cpp 源码（含 MinGW 兼容处理）
pwsh -File scripts\setup.ps1
#    默认从 hf-mirror 下载；海外可用 -Endpoint https://huggingface.co/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M
#    已经下过：-SkipSnapshot；只想补 venv/源码：-SkipSnapshot / -SkipLlamaCpp / -SkipVenv

# 2) 构建静态库 mtmd + cpp_vision_t.exe（g++/cmake 不在 PATH 时先设 APUS_TOOLCHAIN_DIR 指向其 bin 目录）
pwsh -File scripts\build.ps1
#    只改 C++ 后重编：-SkipLibs；并行度：-Jobs 8；make 路径：-Make <path> 或 $env:APUS_MAKE
#    可选 GPU 视觉塔（优先 CUDA）：装 CUDA Toolkit + VS C++ 生成工具 + Ninja 后 pwsh -File scripts\build.ps1 -Cuda
#      （产物 .build\build-cuda\bin\cpp_vision_t_cuda.exe，运行库 DLL 自动复制到同目录；-SkipLibs 只重链 exe）
#    备选 GPU 视觉塔：pwsh -File scripts\build.ps1 -Vulkan（需 Vulkan SDK；产物 .build\build-vulkan\bin\cpp_vision_t_vk.exe）

# 3) 校验官方快照（应为 47 项 OK，退出码 0）
pwsh -File scripts\run_quickstart.ps1 verify
```

产物：

- `apus-reflex4/`：官方 49 个文件（`SHA256SUMS` 47 条全部可校验，含 Q4_K_M 35.5 GB、mmproj 899 MB、`runtime/`、`examples/`、`tokenizer-compat/`）。**不要修改其中任何文件**，否则 verify 失败。
- `.build/venv/`：Python 3.12 + torch 2.8.0（CPU）+ transformers 5.27.1 + safetensors/numpy/sentencepiece/pillow（官方固定版本）。
- `.build/llama.cpp-ca717f3052fc52acb9c0849df901ced6dab34150/`：固定 commit 源码（tar 包 SHA-256 已核对）。
- `.build/build-static/bin/cpp_vision_t.exe`：本仓库 `native/cpp_vision_serve.cpp` 编出的可执行文件（13.4 MB，静态链接）。它保留官方 `runtime/cpp_hidden.cpp` 的全部模式（`hidden` / `generate` / `vision` / `vision-generate` / `tokenize` / `validate`），并增加 `serve` 常驻模式（全量/快照恢复/保存/续 decode/释放/视觉共 6 种操作）、`APUS_NCTX`、`APUS_BATCH` 与 Windows 二进制 stdio 处理。`apus_fast.py`、`apus_daemon.py` 与 `run_quickstart.ps1` 都调用它。
- `.build/build-cuda/bin/cpp_vision_t_cuda.exe`（可选，`-Cuda` 构建）：启用 CUDA 视觉塔的同一份源码（MSVC 链接，72.2 MB，同目录附 `cudart64_*` / `cublas64_*` / `cublasLt64_*` DLL），用于 `--vision-gpu` 的 GPU 视觉塔；解码器仍固定在 CPU（`offloaded 0/41 layers to GPU`），但用 MSVC + CUDA 工具链编译，文本概率与 MinGW 静态版不逐位一致（如 smoke depth 1：0.9865 / 0.0135 vs 0.9820 / 0.0180）。`apus_daemon.py` 未指定 `--exe` 时优先选它，其次 `cpp_vision_t_vk.exe`，都没有则回退 `cpp_vision_t.exe`；`apus_fast.py` 仍需显式传 `--exe` 与 `--vision-gpu`。
- `.build/build-vulkan/bin/cpp_vision_t_vk.exe`（可选，`-Vulkan` 构建）：启用 Vulkan 后端的同一份源码（28.7 MB），用于 `--vision-gpu` 的 GPU 视觉塔；解码器仍固定在 CPU，文本题输出与 CPU 版逐位一致。`apus_daemon.py` 在 CUDA 构建不存在时自动选用它，都没有则回退 `.build/build-static/bin/cpp_vision_t.exe`；`apus_fast.py` 仍需显式传 `--exe` 与 `--vision-gpu`。

### setup.ps1 做了什么

1. 用 HF tree API 列出 `APUS-Reflex4-GGUF-Q4_K_M` 仓库全部文件，逐文件 `curl -C -` 断点续传（20 次重试），已存在且大小一致的文件跳过；日志写 `.build/setup.log`。
2. 若 `.build/venv` 不存在则创建（优先 `uv venv --python 3.12`，否则 `python -m venv`），缺包时安装：`torch==2.8.0`（`--index-url https://download.pytorch.org/whl/cpu`）+ `transformers==5.27.1 safetensors numpy sentencepiece pillow`。
3. 下载 `llama.cpp` 固定 commit `ca717f3052fc52acb9c0849df901ced6dab34150` 的 tarball（SHA-256 `1db4c0ce…` 校验）解压到 `.build`，并对构建副本做 MinGW-w64 头文件兼容处理（幂等，已有处理则跳过）。

### build.ps1 做了什么

1. `cmake -G "MinGW Makefiles"` 配置 `.build/llama.cpp-…` 到 `.build/build-static`（`BUILD_SHARED_LIBS=OFF`、`GGML_METAL/CUDA/OPENMP=OFF`、`GGML_VULKAN=OFF`、`LLAMA_BUILD_TOOLS=ON` 等，只构建 `mtmd` 目标），然后 `make -j8 mtmd`；日志 `.build/build-libs.log`。
2. 用 `g++ -std=c++17 -O2 -DNDEBUG -DAPUS_MTMD` 链接静态库 `mtmd/llama/ggml/ggml-cpu/ggml-base/vendor-wuffs`，把 `native/cpp_vision_serve.cpp` 编译为 `cpp_vision_t.exe`（加 serve / `APUS_NCTX` / `APUS_BATCH` / `_setmode`）。
3. `-Cuda` 时先通过 `vswhere` 导入 VS2022 `vcvars64.bat` 的 MSVC 环境，再以 `-G Ninja` 配置 `.build/build-cuda`（`GGML_CUDA=ON`、`CMAKE_CUDA_ARCHITECTURES=native`，日志 `.build/build-libs-cuda.log`）并 `cmake --build --target mtmd`；然后用 `cl /MD` 链接 `mtmd/llama/ggml/ggml-cpu/ggml-cuda/ggml-base/vendor-wuffs/vendor-hash` 与 CUDA 库（`cudart` / `cublas` / `cublasLt` / `cuda`）生成 `cpp_vision_t_cuda.exe`（日志 `.build/build-serve-cuda.log`），并把 `cudart64_*` / `cublas64_*` / `cublasLt64_*` DLL 复制到同目录；解码器仍固定在 CPU。
4. `-Vulkan` 时改为配置 `.build/build-vulkan`（`GGML_VULKAN=ON`，日志 `.build/build-libs-vulkan.log`），并额外链接 `ggml-vulkan`、`shaderc_combined`、`vulkan-1` 生成 `cpp_vision_t_vk.exe`；解码器仍固定在 CPU（`params.devices` 仅 CPU、`op_offload=false`）。

> 说明：官方 `runtime/cpp_hidden.cpp` 保持原样（`SHA256SUMS` 覆盖）；本仓库统一使用 `native/cpp_vision_serve.cpp` 编译的 `cpp_vision_t.exe`（保留官方全部模式，并加入 `serve` 模式、`APUS_NCTX`、`APUS_BATCH` 与 Windows 二进制 stdio 处理）。官方 Python 代码（`runtime/portable.py`、`runtime/cpp.py`、`runtime/decision.py`）原样复用，`run_quickstart.ps1` 把 `APUS_CPP_HIDDEN` 指向该 exe 后 `doctor` / `check` / `decide` 均可用。

## 4. 运行

```powershell
$py = '.build\venv\Scripts\python.exe'

# 离线批量跑题（进程内常驻 serve，多题复用）
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\quick.jsonl --depth 3 --threads 12 --timing
& $py scripts\apus_fast.py check --depth 1 --timing        # smoke.jsonl
# 图像题：同一常驻进程内跑（懒加载并缓存视觉塔，首次较慢）
# 离线 CLI 默认保持官方原始像素 + CPU；可显式指定尺寸/token/GPU（默认线程 12；vision.jsonl 的 v02 是 6 帧）
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --threads 12 --timing
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --vision-max-side 512 --timing
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --vision-image-tokens 360 --timing
#    GPU 视觉塔（需先 -Cuda 或 -Vulkan 构建）：加 --vision-gpu 与对应 exe（优先 CUDA 构建）
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --threads 12 --vision-gpu --exe .build\build-cuda\bin\cpp_vision_t_cuda.exe --timing
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --threads 12 --vision-gpu --exe .build\build-vulkan\bin\cpp_vision_t_vk.exe --timing

# 常驻 HTTP 决策服务（适合游戏循环；默认 127.0.0.1:8765；会话前缀快照默认开启）
# 默认视觉：1 帧 / 每帧 360 图像 token / 宽 ≤1280、高 ≤720；存在 CUDA 构建时优先用 CUDA 视觉塔，其次 Vulkan（--vision-gpu 默认开）
& $py scripts\apus_daemon.py --port 8765 --threads 12 --depth 3 --n-ctx 4096
#   游戏快路径建议加：--max-recent 8 --max-digest 8 --max-state-chars 300
#   前缀快照：--prefix-min 32 --prefix-slots 8；关闭：--no-prefix-cache
#   视觉配置：--vision-image-tokens 360（每帧预算）--vision-max-width 1280 --vision-max-height 720
#             --vision-max-side N（额外最长边上限，默认 0）--vision-frames 1|6（默认 1，6 帧需显式开启）
#             --no-vision-gpu（关闭 GPU 视觉塔；无 CUDA/Vulkan 构建时自动回退 CPU）
#   指定 exe：--exe .build\build-static\bin\cpp_vision_t.exe（强制 CPU）或 --exe .build\build-vulkan\bin\cpp_vision_t_vk.exe
#   长上下文「深思」另起一个实例：--port 8766 --n-ctx 16384

# 健康检查 / 预热 / 单次决策（/health 会显示实际 vision_build / vision_gpu / vision_exe 等）
curl.exe -s http://127.0.0.1:8765/health
curl.exe -s -X POST http://127.0.0.1:8765/warmup -H "Content-Type: application/json" -d "{}"
curl.exe -s -X POST http://127.0.0.1:8765/decide -H "Content-Type: application/json" --data-binary "@row.json"

# 无游戏跑内置 Demo（4 步通关；写步骤日志）
& $py scripts\game_client.py --demo --steps 8 --interval 0 --log logs\demo_run.jsonl

# 真实游戏窗口：列出窗口，按进程名/窗口标题/窗口 id 选窗，截帧发给 daemon 并按选项执行键鼠动作
& $py scripts\game_client.py --list-windows
& $py scripts\game_client.py --process-name Game.exe --steps 0 --interval 0 --log logs\game_run.jsonl
#   Ctrl+F12 急停（或 Ctrl+C）；--dry-run 只截帧请求不注入输入；--start-delay 5 倒计时后激活窗口
#   选窗：--window-id 0x... 或 --window-title 子串；多 profile：--game <name>（在 game_actions.json 的 games 下定义）
#   截帧：--capture-region client|window|monitor，--capture-method screen|print；六帧：--frames 6（服务端要 --vision-frames 6）
```

`row.json` 是一行官方 schema：

```json
{"id":"step-1","kind":"choice","state":"金币 120，铁剑售价 100。","question":"现在应该买下铁剑吗？","options":["买下铁剑","先不买"],"option_ids":["0","1"]}
```

图像题可在同一行里去掉官方 `frames`，改用传输键内联一帧 base64 PNG/JPEG（随请求体发送，服务端按默认 1 帧 / 360 图像 token / ≤1280×720 归一化并缓存）：

```json
{"id":"frame-1","kind":"choice","state":"你在操作一台 Windows PC 上的游戏。","question":"观察当前游戏画面，下一步最应该执行哪个动作？","options":["向前移动","原地等待"],"option_ids":["0","1"],"frame_b64":"<base64 PNG/JPEG>"}
```

返回里会带 `vision: {frames, frame_sizes, image_tokens, image_tokens_per_frame, gpu}`。`frames_b64` 接受 1 或 6 帧的 base64 列表；默认服务只接受 1 帧，6 帧需以 `--vision-frames 6` 启动。也可以继续用路径 `frames`（相对 `--media-root`，默认官方 examples 目录），服务端同样归一化后跑。图像 token 与尺寸上限由服务端参数决定，帧数由客户端请求决定。

或直接用会话接口（客户端只发增量观察，服务端组装 state）：

```powershell
curl.exe -s -X POST http://127.0.0.1:8765/session/observe -H "Content-Type: application/json" -d '{"session_id":"s1","text":"金币 120，铁剑售价 100。","kind":"fact"}'
curl.exe -s -X POST http://127.0.0.1:8765/session/decide -H "Content-Type: application/json" -d '{"session_id":"s1","question":"现在应该买下铁剑吗？","options":["买下铁剑","先不买"],"kind":"choice"}'
#    带画面时在同一个 JSON 里加 "frame_b64":"<base64>"（或 "frames_b64":[...]）
curl.exe -s -X POST http://127.0.0.1:8765/session/state -H "Content-Type: application/json" -d '{"session_id":"s1"}'
```

### 官方 quickstart 包装（可选）

`scripts/run_quickstart.ps1` 把环境变量设好后转发给 `apus-reflex4/quickstart.sh`（Git Bash），参数里的相对路径相对于 `apus-reflex4/`：

```powershell
pwsh -File scripts\run_quickstart.ps1 verify
pwsh -File scripts\run_quickstart.ps1 doctor
pwsh -File scripts\run_quickstart.ps1 check --depth 1
pwsh -File scripts\run_quickstart.ps1 decide --input examples\quick.jsonl --depth 3
pwsh -File scripts\run_quickstart.ps1 decide --input examples\vision.jsonl --depth 3
```

## 5. 环境变量

| 变量 | 作用 |
|---|---|
| `APUS_REFLEX4_ROOT` | 官方快照目录，默认 `<repo>/apus-reflex4` |
| `APUS_NCTX` | serve 进程上下文窗口（256..65536，默认 4096），由 `--n-ctx` 自动设置 |
| `APUS_BATCH` | prefill batch/ubatch 大小（默认 128；同时也是前缀快照的对齐单位：快照点只取该值的整数倍。改动它会改变输出的浮点细节） |
| `APUS_VISION_GPU` | `1` 时视觉塔用 GPU（仅 CUDA/Vulkan 构建生效，自动选独显；CPU 版 exe 忽略）。`apus_daemon.py` 的 `--vision-gpu` 默认开，使用 CUDA/Vulkan 版 exe 时自动设为 `1`；`apus_fast.py` 需显式加 `--vision-gpu` |
| `APUS_VISION_TIMING` | `1` 时在 serve 日志打印视觉塔初始化与 tokenize/encode/LLM 耗时拆分 |
| `APUS_TOOLCHAIN_DIR` | 构建时加入 PATH 的 MinGW bin 目录 |
| `APUS_MAKE` | 构建时显式指定 make 可执行文件 |
| `APUS_PYTHON` / `APUS_CPP_HIDDEN` / `APUS_ENV_HOME` | 官方 `quickstart.sh` 读取的路径，`run_quickstart.ps1` 默认填好（`APUS_CPP_HIDDEN` 指向 `cpp_vision_t.exe`） |
| `PYTHONUTF8=1` | 简体中文 Windows 必需（否则读 UTF-8 JSONL 报 `UnicodeDecodeError`）；脚本内部已处理 |
| `OMP_NUM_THREADS=2` | 限制 torch 决策头线程，避免和 serve 抢核（`run_quickstart.ps1` 默认设） |

## 6. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `UnicodeDecodeError` 读 examples/*.jsonl | 设 `$env:PYTHONUTF8='1'`（`run_quickstart.ps1` 已设） |
| `cmake` 找不到 g++/make | 设 `$env:APUS_TOOLCHAIN_DIR`、`$env:APUS_MAKE` 或把工具加入 PATH |
| `-Cuda` 构建报缺 nvcc / vswhere / ninja | 安装 CUDA Toolkit（或设 `CUDA_PATH` / 传 `-CudaPath`）、VS2022「使用 C++ 的桌面开发」与 Ninja；`-CudaArch` 默认 `native`，可显式如 `-CudaArch 89` |
| 首次决策 6–20 s、之后 2–3 s | 正常：首次请求把用到的专家页读入页缓存（mmap 缺页）；先 `/warmup` 或发一次热身请求 |
| 新题偶发变慢 | 模型 33 GiB > 物理内存，新专家页会顶掉旧页；关掉其他占内存程序、保持 serve 常驻 |
| `quickstart.sh verify` 失败 | `apus-reflex4/` 内文件被改过；删除被改文件后重新 `setup.ps1` 下载（`setup.ps1` 按大小跳过完整文件；必要时手动删除该文件） |
| `/decide` 报 400 | 请求不是一行官方 schema（缺字段/多余字段/kind 与选项数不合法）；错误信息在 `{"error": ...}` |
| 会话接口 404 | `session_id` 未知或路由不存在；先 `/session/observe` 创建或显式 `/session/reset` 后重试 |
| 视觉题很慢 | 主耗时是 CPU LLM prefill（图像 token + 文本）；首轮约 19–23 s、热态 10–15 s（原分辨率 CPU）。daemon 默认已按每帧 360 图像 token、宽 ≤1280、高 ≤720 缩放并缓存，存在 `-Cuda` / `-Vulkan` 构建时自动把视觉塔放 GPU（优先 CUDA：稳态 encode 0.68 / 1.27 s，塔初始化约 16 s 一次性；Vulkan 热态 8.2 / 13.9 s；非逐位一致）；还慢可调小 `--vision-image-tokens` 或加 `--vision-max-side 512`（v01 热态 6 s）/ `256`（官方最小网格 352×224；热态 3.9 / 13.4 s）；只做低频/后台 |
| `/health` 里 `vision_gpu:false` / `vision_build:"cpu"` | 没有 `.build/build-cuda/bin/cpp_vision_t_cuda.exe` 或 `.build/build-vulkan/bin/cpp_vision_t_vk.exe`（先 `pwsh -File scripts\build.ps1 -Cuda` 或 `-Vulkan`），或显式传了 CPU 版 `--exe`，或加了 `--no-vision-gpu`；`vision_build` 如实显示实际生效的 `cuda` / `vulkan` / `cpu` |
| `/decide` 报 `server allows at most 1 frame(s)` | daemon 默认 `--vision-frames 1`；6 帧片段需以 `--vision-frames 6` 启动，客户端同时加 `--frames 6` |
| 客户端找不到窗口 / 匹配多个窗口 | 先 `& $py scripts\game_client.py --list-windows` 看 `hwnd/pid/process/title`；用 `--process-name`（可省略 `.exe`）或 `--window-title` 子串，多个匹配时用 `--window-id 0x...` 精确指定；都不传时取前台窗口 |
| 客户端无法激活游戏窗口 | 会提示 10 s 内手动 Alt+Tab 或点击切到游戏窗口（期间 Ctrl+F12 可停）；部分独占/管理员权限进程需要以同等权限运行客户端 |
| 键鼠没反应 / 视角转多或转少 | 输入走 `SendInput` 物理扫键码（与系统键盘布局无关，但游戏内改键需对应改 `game_actions.json`）；相对鼠标位移受 Windows 指针加速影响，建议关闭「提高指针精确度」；可用 `--dry-run` 先确认截帧与选项，再检查 `--capture-method print` |
| 截出来是黑屏/不完整 | 默认 `--capture-region client --capture-method screen` 用 GDI 截客户区；被遮挡或独占全屏时可试 `--capture-method print`、`--capture-region window` 或 `--capture-region monitor`；有反截屏保护的游戏需改用其他抓屏方案 |
| 多步会话没有变快 | 前缀快照要求 prompt 前 128 token 的整数倍前缀稳定：`recent` 环形缓冲回绕或 `max_state_chars` 截断后，公共前缀通常不足 128 token，会自动回退全量 prefill；保持 digest 为较长的稳定事实即可继续命中 |
| 中文路径/编码 | 建议仓库放在纯 ASCII 路径（避免中文与空格） |

## 7. 清理与重置

- 删 `.build/` 可重置 venv / 源码 / 编译产物（重新跑 `setup.ps1` + `build.ps1`）。
- 删 `apus-reflex4/` 后重新 `setup.ps1` 会重新下载官方快照（约 37 GB）。
- 本仓库所有脚本都不写入 `apus-reflex4/`，日志只进 `.build/` 与 `logs/`。
