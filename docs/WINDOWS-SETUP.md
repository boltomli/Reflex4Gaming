# 在原生 Windows 上部署与运行

目标：不装 WSL、不用管理员权限，在 Windows 10/11 x64 上用 PowerShell + Git Bash 跑起常驻决策服务。

## 1. 硬件与系统

| 项 | 要求 / 建议 |
|---|---|
| 内存 | **32 GB 推荐**（模型 33.08 GiB 大于物理内存也能跑：mmap 懒加载只换入用到的专家页；内存越大页缓存越稳） |
| 磁盘 | NVMe SSD，预留 ~40 GB 给官方快照（已含 Q4_K_M + mmproj），另留 ~5 GB 给构建产物 |
| CPU | 8 核及以上（建议 12 线程；8 线程可用但慢 20–25%；线程数不必超过物理核数太多） |
| GPU | 可选：支持 Vulkan 的独立显卡（仅用于可选的 GPU 视觉塔；LLM 始终用 CPU，见 [PERFORMANCE.md](PERFORMANCE.md) §7） |
| 系统 | Windows 10/11 x64，PowerShell 7（`pwsh`）与 Git Bash（`bash`），普通用户即可 |

## 2. 需要安装的工具

- **Git for Windows**（提供 `bash` 与 `curl`；`quickstart.sh verify` 需要 `sha256sum`/`shasum`）
- **Python 3.12** 或 [uv](https://docs.astral.sh/uv/)（`uv` 可自动拉 3.12 并建 venv）
- **MinGW-w64 工具链**：`g++`（C++17）、`cmake`、`make`（或用 `mingw32-make`）。把 g++/cmake 所在目录加入 PATH，或构建时设 `APUS_TOOLCHAIN_DIR`
- 可选（GPU 视觉塔）：Vulkan SDK（提供头文件/库与 shader 工具）；设置 `VULKAN_SDK`，或构建时传 `-VulkanSdk`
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
#    可选 GPU 视觉塔：pwsh -File scripts\build.ps1 -Vulkan（需 Vulkan SDK；产物 .build\build-vulkan\bin\cpp_vision_t_vk.exe）

# 3) 校验官方快照（应为 47 项 OK，退出码 0）
pwsh -File scripts\run_quickstart.ps1 verify
```

产物：

- `apus-reflex4/`：官方 49 个文件（`SHA256SUMS` 47 条全部可校验，含 Q4_K_M 35.5 GB、mmproj 899 MB、`runtime/`、`examples/`、`tokenizer-compat/`）。**不要修改其中任何文件**，否则 verify 失败。
- `.build/venv/`：Python 3.12 + torch 2.8.0（CPU）+ transformers 5.27.1 + safetensors/numpy/sentencepiece/pillow（官方固定版本）。
- `.build/llama.cpp-ca717f3052fc52acb9c0849df901ced6dab34150/`：固定 commit 源码（tar 包 SHA-256 已核对）。
- `.build/build-static/bin/cpp_vision_t.exe`：本仓库 `native/cpp_vision_serve.cpp` 编出的可执行文件（13.4 MB，静态链接）。它保留官方 `runtime/cpp_hidden.cpp` 的全部模式（`hidden` / `generate` / `vision` / `vision-generate` / `tokenize` / `validate`），并增加 `serve` 常驻模式（全量/快照恢复/保存/续 decode/释放/视觉共 6 种操作）、`APUS_NCTX`、`APUS_BATCH` 与 Windows 二进制 stdio 处理。`apus_fast.py`、`apus_daemon.py` 与 `run_quickstart.ps1` 都调用它。
- `.build/build-vulkan/bin/cpp_vision_t_vk.exe`（可选，`-Vulkan` 构建）：启用 Vulkan 后端的同一份源码（28.7 MB），用于 `--vision-gpu` 的 GPU 视觉塔；解码器仍固定在 CPU，文本题输出与 CPU 版逐位一致。

### setup.ps1 做了什么

1. 用 HF tree API 列出 `APUS-Reflex4-GGUF-Q4_K_M` 仓库全部文件，逐文件 `curl -C -` 断点续传（20 次重试），已存在且大小一致的文件跳过；日志写 `.build/setup.log`。
2. 若 `.build/venv` 不存在则创建（优先 `uv venv --python 3.12`，否则 `python -m venv`），缺包时安装：`torch==2.8.0`（`--index-url https://download.pytorch.org/whl/cpu`）+ `transformers==5.27.1 safetensors numpy sentencepiece pillow`。
3. 下载 `llama.cpp` 固定 commit `ca717f3052fc52acb9c0849df901ced6dab34150` 的 tarball（SHA-256 `1db4c0ce…` 校验）解压到 `.build`，并对构建副本做 MinGW-w64 头文件兼容处理（幂等，已有处理则跳过）。

### build.ps1 做了什么

1. `cmake -G "MinGW Makefiles"` 配置 `.build/llama.cpp-…` 到 `.build/build-static`（`BUILD_SHARED_LIBS=OFF`、`GGML_METAL/CUDA/OPENMP=OFF`、`GGML_VULKAN=OFF`、`LLAMA_BUILD_TOOLS=ON` 等，只构建 `mtmd` 目标），然后 `make -j8 mtmd`；日志 `.build/build-libs.log`。
2. 用 `g++ -std=c++17 -O2 -DNDEBUG -DAPUS_MTMD` 链接静态库 `mtmd/llama/ggml/ggml-cpu/ggml-base/vendor-wuffs`，把 `native/cpp_vision_serve.cpp` 编译为 `cpp_vision_t.exe`（加 serve / `APUS_NCTX` / `APUS_BATCH` / `_setmode`）。
3. `-Vulkan` 时改为配置 `.build/build-vulkan`（`GGML_VULKAN=ON`，日志 `.build/build-libs-vulkan.log`），并额外链接 `ggml-vulkan`、`shaderc_combined`、`vulkan-1` 生成 `cpp_vision_t_vk.exe`；解码器仍固定在 CPU（`params.devices` 仅 CPU、`op_offload=false`）。

> 说明：官方 `runtime/cpp_hidden.cpp` 保持原样（`SHA256SUMS` 覆盖）；本仓库统一使用 `native/cpp_vision_serve.cpp` 编译的 `cpp_vision_t.exe`（保留官方全部模式，并加入 `serve` 模式、`APUS_NCTX`、`APUS_BATCH` 与 Windows 二进制 stdio 处理）。官方 Python 代码（`runtime/portable.py`、`runtime/cpp.py`、`runtime/decision.py`）原样复用，`run_quickstart.ps1` 把 `APUS_CPP_HIDDEN` 指向该 exe 后 `doctor` / `check` / `decide` 均可用。

## 4. 运行

```powershell
$py = '.build\venv\Scripts\python.exe'

# 离线批量跑题（进程内常驻 serve，多题复用）
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\quick.jsonl --depth 3 --threads 12 --timing
& $py scripts\apus_fast.py check --depth 1 --timing        # smoke.jsonl
# 图像题：同一常驻进程内跑（懒加载并缓存视觉塔，首次较慢）；大截图可加 --vision-max-side 512
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --threads 12 --timing
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --vision-max-side 512 --timing
#    可选 GPU 视觉塔（需先 -Vulkan 构建）：加 --vision-gpu 与 Vulkan 版 exe
& $py scripts\apus_fast.py decide --input apus-reflex4\examples\vision.jsonl --depth 1 --threads 12 --vision-gpu --exe .build\build-vulkan\bin\cpp_vision_t_vk.exe --timing

# 常驻 HTTP 决策服务（适合游戏循环；默认 127.0.0.1:8765；会话前缀快照默认开启）
& $py scripts\apus_daemon.py --port 8765 --threads 12 --depth 3 --n-ctx 4096
#   游戏快路径建议加：--max-recent 8 --max-digest 8 --max-state-chars 300
#   前缀快照：--prefix-min 32 --prefix-slots 8；关闭：--no-prefix-cache
#   图像题降分辨率：--vision-max-side 512（默认 0 = 保持原像素）
#   GPU 视觉塔（可选）：加 --exe .build\build-vulkan\bin\cpp_vision_t_vk.exe --vision-gpu
#   长上下文「深思」另起一个实例：--port 8766 --n-ctx 16384

# 健康检查 / 预热 / 单次决策
curl.exe -s http://127.0.0.1:8765/health
curl.exe -s -X POST http://127.0.0.1:8765/warmup -H "Content-Type: application/json" -d "{}"
curl.exe -s -X POST http://127.0.0.1:8765/decide -H "Content-Type: application/json" --data-binary "@row.json"

# 无游戏跑内置 Demo（4 步通关；写步骤日志）
& $py scripts\game_client.py --demo --steps 8 --interval 0 --log logs\demo_run.jsonl
```

`row.json` 是一行官方 schema：

```json
{"id":"step-1","kind":"choice","state":"金币 120，铁剑售价 100。","question":"现在应该买下铁剑吗？","options":["买下铁剑","先不买"],"option_ids":["0","1"]}
```

或直接用会话接口（客户端只发增量观察，服务端组装 state）：

```powershell
curl.exe -s -X POST http://127.0.0.1:8765/session/observe -H "Content-Type: application/json" -d '{"session_id":"s1","text":"金币 120，铁剑售价 100。","kind":"fact"}'
curl.exe -s -X POST http://127.0.0.1:8765/session/decide -H "Content-Type: application/json" -d '{"session_id":"s1","question":"现在应该买下铁剑吗？","options":["买下铁剑","先不买"],"kind":"choice"}'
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
| `APUS_VISION_GPU` | `1` 时视觉塔用 GPU（仅 Vulkan 构建生效；等价于 `--vision-gpu`，自动选独显） |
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
| 首次决策 6–20 s、之后 2–3 s | 正常：首次请求把用到的专家页读入页缓存（mmap 缺页）；先 `/warmup` 或发一次热身请求 |
| 新题偶发变慢 | 模型 33 GiB > 物理内存，新专家页会顶掉旧页；关掉其他占内存程序、保持 serve 常驻 |
| `quickstart.sh verify` 失败 | `apus-reflex4/` 内文件被改过；删除被改文件后重新 `setup.ps1` 下载（`setup.ps1` 按大小跳过完整文件；必要时手动删除该文件） |
| `/decide` 报 400 | 请求不是一行官方 schema（缺字段/多余字段/kind 与选项数不合法）；错误信息在 `{"error": ...}` |
| 会话接口 404 | `session_id` 未知或路由不存在；先 `/session/observe` 创建或显式 `/session/reset` 后重试 |
| 视觉题很慢 | 主耗时是 CPU LLM prefill（图像 token + 文本），视觉塔热态 encode 仅 2.5–3.1 s；首轮约 19–23 s、热态 10–15 s。大截图加 `--vision-max-side 512`（v01 热态 6 s）或 `256`（直接生成官方最小网格 352×224；热态 3.9 / 13.4 s，首轮 11.3 / 17.5 s）；可选 `-Vulkan` 构建 + `--vision-gpu` 把视觉塔放 GPU（热态 8.2 / 13.9 s，非逐位一致）；只做低频/后台 |
| 多步会话没有变快 | 前缀快照要求 prompt 前 128 token 的整数倍前缀稳定：`recent` 环形缓冲回绕或 `max_state_chars` 截断后，公共前缀通常不足 128 token，会自动回退全量 prefill；保持 digest 为较长的稳定事实即可继续命中 |
| 中文路径/编码 | 建议仓库放在纯 ASCII 路径（避免中文与空格） |

## 7. 清理与重置

- 删 `.build/` 可重置 venv / 源码 / 编译产物（重新跑 `setup.ps1` + `build.ps1`）。
- 删 `apus-reflex4/` 后重新 `setup.ps1` 会重新下载官方快照（约 37 GB）。
- 本仓库所有脚本都不写入 `apus-reflex4/`，日志只进 `.build/` 与 `logs/`。
