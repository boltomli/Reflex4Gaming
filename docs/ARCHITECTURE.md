# 游戏接入架构（常驻 serve 模式）

本仓库的唯一主线：把 APUS-Reflex4 作为**本机（localhost）常驻决策服务**供游戏调用。模型不生成自由文本，只做「给定 `state` + `question` + `options` → 选一个 `option_id`」的打分决策（`kind` 为 `choice` / `noul`(false|true) / `score`，可选 `depth` 1–3 做多步复核）。实测一次决策 2–5 s，因此它只能放在「慢思考」层，不进帧循环。

## 1. 设计原则

1. **决策与执行解耦**：模型只在「值得想一下」的时刻被调用（选项菜单出现、场景切换、卡住、目标变化、低频 tick）；按键/鼠标/寻路等实时操作由客户端的本地脚本层完成，不经过模型。
2. **短 prompt 快路径 + 长上下文慢路径**：默认每请求清空上下文后全量 prefill（多步会话可用 batch 对齐的前缀快照复用，见 §4.4），所以高频决策的 `state` 必须短（几百 token）；大上下文（`--n-ctx` 加大）只留给异步的「深思/规划」。
3. **会话记忆放在服务端**：客户端只上报零散观察（事件/事实），服务端维护 digest（已确认事实与计划）+ recent（最近事件环形缓冲）并组装 state，客户端不必每次重传整段历史。
4. **单模型串行**：只有一个模型实例（解码器固定在 CPU，视觉塔优先用 GPU：CUDA 构建 → Vulkan 构建 → 回退 CPU），所有请求在服务端排队（RLock），客户端超时/重试/退避，不做并发压测式调用。
5. **失败可降级**：daemon 掉线/超时/返回非法选项时，客户端退回本地脚本策略并继续游戏；停滞守卫检测「做了但没进展」时注入反思事件再问模型。

## 2. 组件图

```
 ┌────────────────────────── 游戏进程 ──────────────────────────┐
 │  画面/内存/日志                                                │
 └─────────────┬───────────────────────────────▲────────────────┘
               │ capture                       │ execute(action)
        ┌──────▼──────┐                 ┌──────┴──────┐
        │ GameAdapter │── events/facts ─▶│ GameClient  │
        │ (每游戏实现)  │◀── question ─────│ StallGuard  │
        └─────────────┘                 │ StepLog     │
                                        └──────┬──────┘
                                    HTTP 127.0.0.1:8765
                                        ┌──────▼────────────────────────────┐
                                        │ scripts/apus_daemon.py             │
                                        │  Engine: RLock 串行                 │
                                        │   ├─ SessionStore (digest+recent)  │
                                        │   ├─ DecisionRuntime (torch 决策头)│
                                        │   └─ HiddenServer (常驻 cpp 进程)   │
                                        └──────┬────────────────────────────┘
                                     stdio  │ [n][op] 协议 → n×2048 f32（op0 全量 / op1 恢复 / op2 保存 / op3 续 decode / op4 释放 / op5 视觉）
                                        ┌──────▼────────────────────────────┐
                                        │ cpp_vision_t.exe serve             │
                                        │  Q4_K_M + mmap + 12 线程 + n_ctx   │
                                        │  前缀快照 slot + 常驻视觉塔（可选 mmproj）│
                                        └───────────────────────────────────┘
                        (图像题，低频) 客户端截帧 → daemon 归一化（默认 1 帧 / 360 图像 token / ≤1280×720）→ 同一 serve 进程 op 5（缓存视觉塔；GPU 优先：有 CUDA 构建用 CUDA，其次 Vulkan，否则 CPU）
```

| 组件 | 职责 | 不做什么 |
|---|---|---|
| `GameAdapter`（每个游戏实现） | 抓屏/读状态 → 抽象事件与事实；把抽象动作落到键鼠 | 不直接调模型 |
| `GameClient`（`scripts/game_client.py`） | 观察→请求→执行→记录的主循环；超时重试与降级；`WindowGameAdapter` 负责选窗、截帧（`scripts/windows_game.py`）、按 `game_actions.json` 映射键鼠动作 | 不维护模型上下文；不缩放截图（交给服务端） |
| `StallGuard` | 连续无进展/重复选择检测，触发反思事件或重置 | 不自己改选项 |
| `StepLog` | 每步 JSONL（问题/选项/选择/概率/耗时/进度） | 不参与决策 |
| `apus_daemon` | 会话记忆、state 组装、排队、HTTP 接口、warmup、会话前缀快照槽位 | 不做游戏逻辑 |
| `HiddenServer`（serve 常驻） | 持有模型、权重页缓存、上下文、前缀快照与可选视觉塔（CPU，或 CUDA/Vulkan 构建的 GPU 塔），批处理 prefill | 默认全量 prefill；快照只在 batch 对齐位置保存/恢复；解码器始终在 CPU |
| `DecisionRuntime`（官方 `runtime/`） | 官方 schema 校验、特征化、融合决策头打分 | 不生成文本 |

## 3. 协议（本地 HTTP，JSON）

| 方法 | 路径 | 请求体 | 响应要点 |
|---|---|---|---|
| GET | `/health` | — | `ok, gguf, threads, n_ctx, default_depth, warmed, uptime_s, requests, last_total_ms, prefix_cache, prefix_min, vision_max_side, vision_image_tokens, vision_max_width, vision_max_height, vision_frames, vision_gpu, vision_exe, vision_build, sessions[]` |
| POST | `/warmup` | `{}` 可选 `session_id` | 跑一次 1-token 前向把模型与 overlay 预热；`{warmed, ms}` |
| POST | `/decide` | 一行官方 schema（`id,kind,state,question,options,option_ids`，可带 `depth`；图像题带路径 `frames`，或传输键 `frame_b64` / `frames_b64` 内联 base64 PNG/JPEG，可带 `data:` 前缀） | 无状态决策结果 + `timing_ms{forward,total}` + `model{gguf,n_ctx}` + 图像题 `vision{frames,frame_sizes,image_tokens,image_tokens_per_frame,gpu}` |
| POST | `/decide/batch` | JSON 数组或 JSONL | `{results:[...]}` |
| POST | `/session/observe` | `{session_id, text, kind:"event"\|"fact"}`；或 `{session_id, digest:[...]}` 直接覆盖 digest | `{ok, session}` |
| POST | `/session/decide` | `{session_id, question, options, kind:"choice"\|"noul"\|"score", option_ids?, depth?, remember?:true, id?, frame_b64?, frames_b64?}` | 决策结果 + `selected_label` + `session{turns,state_chars,...}` + 图像题 `vision` |
| POST | `/session/state` | `{session_id}` | `{session, state}`（服务端实际组装的 state 文本） |
| POST | `/session/reset` | `{session_id}` | `{ok, reset}` |

错误约定：参数不合法/JSON 非对象 → `400 {"error":"..."}`；未知 session 或路由 → `404`。所有操作在同一个 `RLock` 下串行。

`option_ids` 默认值：`noul` → `["false","true"]`，其余 → `["0","1",...]`（与官方 `runtime/apus/features.py` 一致）。`remember` 默认 true：服务端把「第 N 步：面对「问题」选择了「标签」」追加进 recent。

**视觉配置归属**：

- **帧数由客户端请求决定**：客户端通过 `frame_b64`（1 帧）或 `frames_b64`（1 或 6 帧）内联发帧，或用路径 `frames`；官方 schema 只接受 1 帧或 6 帧，不能内联与路径混用。服务端 `--vision-frames`（默认 1）限制每个请求的最大帧数，超限返回 400 并提示启动时加 `--vision-frames 6`；客户端在发请求前读取 `/health.vision_frames`，不匹配时打印提示并优雅结束。
- **图像 token 与尺寸由服务端决定**：官方预处理器把 32×32 像素网格计为 1 个图像 token（最小 `shortest_edge=65536` 像素，最大 `longest_edge=16777216` 像素）。daemon 默认 `--vision-image-tokens 360`、`--vision-max-width 1280`、`--vision-max-height 720`（`--vision-max-side` 为额外上限，默认 0），按 token 预算与宽高上限等比缩放、32 像素对齐，直接生成官方处理器最终网格（处理器不再二次缩放）；帧按「内容哈希 + 尺寸参数」缓存到 `.build/vision_frames/`，保留最近 256 张。不同输入尺寸的默认输出（宽×高 / 图像 token）示例：1920×1080 → 800×448 / 350，1280×720 → 800×448 / 350，1024×768 → 704×512 / 352，768×480 → 768×480 / 360，640×480 → 640×480 / 300，384×256 → 384×256 / 96。
- **GPU 由服务端决定**：daemon `--vision-gpu` 默认开启（`--no-vision-gpu` 关闭）；`--exe` 未指定时按 CUDA 构建 `cpp_vision_t_cuda.exe` → Vulkan 构建 `cpp_vision_t_vk.exe` → CPU 版 `cpp_vision_t.exe` 选用第一个存在的构建。`/health` 的 `vision_gpu` 只在实际使用 CUDA/Vulkan exe 时为 true，`vision_build` 为 `cuda`/`vulkan`/`cpu`；解码器始终固定在 CPU。客户端只发送窗口原始截图的 PNG/JPEG base64，不缩放；离线 `apus_fast.py` 默认保持原像素 + CPU，需显式传尺寸/GPU 参数。

## 4. 会话记忆与上下文策略

### 4.1 服务端 SessionState

```
digest : 已确认的事实与计划（"fact"，最多 max_digest 行，默认 40）  → 稳定、靠前
recent : 最近发生的事件（"event"，最多 max_recent 行环形，默认 24） → 流动、靠后
turns  : 本会话已做决策次数；每次选择自动记一行 recent
state_text() = "【已确认的事实与计划】\n- ..." + "【最近发生的事件（旧→新）】\n- ..."
超过 max_state_chars(默认 6000) → 保留尾部并加 "（更早的记录已省略）"
```

记忆是**客户端上报的结构化短句**而不是整段历史文本重放，且服务端保证 state 长度有硬上限。

### 4.2 为什么要控制 state 长度

默认每请求 `llama_memory_clear` 后全量 prefill（多步会话可命中 §4.4 的前缀快照，只 decode 增量），单次决策时间 ≈ 固定开销（决策头/调度 ~0.2–0.6 s） + prompt token 数 × ~15–20 ms（热页缓存；新专家页缺页时更高）。实测：

| prompt | depth | 耗时 |
|---|---|---|
| smoke 118 token | 1 | 1.65–1.92 s（热） |
| q01 203 token | 3 | 3.18–3.58 s（重复 warm） |
| quick 8 题（130–203 token） | 3 | 稳态 2.2–3.0 s/题，首题 5.7–7.9 s |
| demo 第 4 步 350 token | 3 | 4.75 s |

实测 token 换算（中文）：state 91 字 → prompt 173 token → 2.82 s；state 338 字 → prompt 350 token → 4.75 s；空 state 的 smoke 118 token → 1.65–1.92 s。即 prompt ≈ 90–100（模板+问题+选项）+ 1.0–1.4 × 汉字数。结论：**快路径 state 预算 ≈ 100–300 字（连同问题/选项共 ~170–400 token → 2.8–5.5 s）**，超过 300–400 字就会滑向 5–8 s 以上。`--max-state-chars` 默认 6000 只是安全帽不是目标值；游戏快路径建议 `--max-recent 8 --max-digest 8 --max-state-chars 300`，长历史放 digest 摘要或交给异步深思。

### 4.3 加大上下文（`--n-ctx`）

- `APUS_NCTX` 编译进 `cpp_vision_t.exe`（clamp 256..65536）；`apus_fast.py` / `apus_daemon.py` 均支持 `--n-ctx` 透传。
- 默认 4096（快路径足够）。**大窗口的用途是低频深思**：把 digest 全文 + 当前局面 + 备选计划交给模型做一次「选计划/总结」，异步执行，结果写回 digest，不阻塞游戏循环。
- 内存与针测试数据见 [PERFORMANCE.md](PERFORMANCE.md)（n_ctx 8192/16384/32768 准确率 0.995–0.998，prefill ≈ 18–20 ms/token）。

上下文内存（Q4_K_M，12 线程，启动 + 1-token 请求后的进程工作集）：

| `n_ctx` | 进程 WS | 相对 4096 增量 | 1-token 首次请求 |
|---|---|---|---|
| 4096（默认） | 2901 MB | — | 1.72 s |
| 8192 | 3001 MB | +100 MB | 1.64 s |
| 16384 | 3202 MB | +201 MB | 1.63 s |
| 32768 | 3604 MB | +402 MB | 1.63 s |
| 65536 | 4407 MB | +803 MB | 1.94 s |

该模型是混合 SSM/递归状态结构，上下文内存随 `n_ctx` 线性增长但系数极小（≈ 25 KB/token），开到 65536 也只多 0.8 GB；限制不在内存而在 prefill 时间。

结论：
- 快路径（T1，2–5 s/次）永远用短 state（≤ 数百 token），默认 `--n-ctx 4096` 足够；
- 长上下文只用于 **T2 异步深思**（`--n-ctx 16384` 或 `32768`，内存代价 <0.5 GB）：把 digest 全文+局面摘要发进去做一次规划/复盘，几十秒到几分钟，不阻塞游戏；
- 视觉题（首轮 19–23 s，热态 10–15 s）同理走异步；daemon 默认已把每帧归一化到 360 图像 token 且宽高 ≤1280×720（768×480 这类小图保持原像素），并把视觉塔放到 GPU（存在 CUDA/Vulkan 构建时，优先 CUDA）；需要更小网格时可调 `--vision-max-side 512`（v01 热态 6 s）或 `--vision-image-tokens`；
- 若要多题并发长上下文，服务端是串行 RLock，长请求会阻塞快请求——需要的话给 T2 单独起一个 daemon 实例（不同端口、独立进程、同一 gguf 由 OS 页缓存共享）。

### 4.4 会话前缀状态快照（默认开启）

多步游戏会话里，下一轮的 state 通常是在上一轮 state 末尾追加新事件/事实；官方 prompt 序列固定为「模板 + state + 问题/选项」，所以相邻两轮共享很长前缀。daemon 为每个会话维护：

- `prev_ids`：上一轮完整 prompt 的 token；`snap_pos`：快照位置（`APUS_BATCH` 的整数倍，默认 128 的倍数）；`prefix_rows`：`[0, snap_pos)` 的 hidden states（约 8 KB/token）。
- serve 进程内对应一个快照 slot（默认每会话一个，`--prefix-slots` 默认 8，slot 满时淘汰最久未更新的会话；每个快照约 69–73 MB；会话 reset/过期时 op4 释放）。`--no-prefix-cache` 关闭，`--prefix-min` 设定最小可缓存前缀（默认 32，实际受 128 对齐约束）。

流程：新 prompt 与 `prev_ids` 求最长公共前缀 B。若已持有快照且 `B ≥ snap_pos`：op1 恢复快照 → decode `[snap_pos, aligned]`（aligned 为 ≤B 的最大 128 倍数；若 aligned == snap_pos 则只恢复）→ op2 在该处重新保存快照 → op3 继续 decode 剩余 token；若 `B < snap_pos` 或尚无快照：全量 prefill，并在 ≤B 的最大 128 倍数处保存快照。返回的 hidden states 由缓存的 `prefix_rows` + 本轮 decode 的行拼接而成。

**为什么必须 batch 对齐**：该混合模型（线性注意/SSM 分块计算）对 prefill 的 batch 切分敏感，非对齐切分会让 hidden states 出现明显浮点偏差；快照点放在 128 的整数倍，恢复后的续 decode 与冷启动全量 prefill 的 batch 网格完全一致，实测 hidden states `max_abs = 0.0`、决策概率差 `0.0`。

**命中条件与收益**：state 追加增长时命中；`recent` 环形缓冲回绕或 `max_state_chars` 截断后，变化点之前的公共前缀只剩「模板 + digest」（需 ≥128 token，即 digest 约 ≥120 字稳定事实），否则自动回退全量 prefill（结果不变，只是没有加速）。实测 depth 1 会话：392/436 token 的步骤从 5.85/6.51 s 降到 4.11/3.08 s；demo 第 4 步（复用 128 token）从 5.01 s 降到 2.94 s；`/session/decide` 的 `timing_ms` 会带 `reused_tokens` / `decoded_tokens` / `prefix_action`。

## 5. 一次决策的时序

1. Adapter 检测到触发条件（选项菜单出现 / 场景切换 / 3 秒无进展 / 15 秒定时 tick）。
2. Client 先 `POST /session/observe` 上报 1–3 条紧凑事实/事件（1–5 ms），或把关键事实合并进 `digest`。
3. Client `POST /session/decide`（timeout 默认 180 s，重试 2 次，退避 0.5 s）。
4. Daemon：组 state → 构造官方 row（内联帧解码后按服务端尺寸缓存）→ `DecisionRuntime.predict`（文本行走会话前缀快照/全量 serve prefill，图像行走常驻视觉 op5；depth 步决策头打分）→ 记录本步选择到 recent → 返回 `selected / selected_label / probs / timing_ms / session`（图像题另带 `vision{frames,frame_sizes,image_tokens,image_tokens_per_frame,gpu}`）。
5. Client 按 `selected` 查出抽象动作并 `execute`，由脚本层落到键鼠；期间 StallGuard 持续看门狗。
6. Client 写 step_log JSONL（字段）：`step, question, options, selected, selected_label, confidence, latency_s, forward_ms, session, stalled, progress, snapshot, events`；图像题另记录服务端返回的 `vision`（实际网格尺寸、图像 token 数、是否 GPU）。
7. 若 StallGuard 判定停滞（连续 N 步 progress=false）→ 注入反思事件（如「注意：最近连续几次行动后局面没有任何变化……」）→ 下一次决策换选项；必要时 `/session/reset` 或降级到深思层。

## 6. 延迟预算与分级

| 层 | 触发 | 延迟目标 | 实测/备注 |
|---|---|---|---|
| T0 本地反射/脚本 | 每帧/按键 | <50 ms | 不经模型 |
| observe | 事件产生时 | 1–5 ms | 纯内存 |
| T1 决策（depth 3，~200 token） | 事件驱动，数十秒一次 | 2–4 s | 2.2–3.0 s 热页；首题 5.7–7.9 s；demo 第 4 步 350 token → 4.4–5.6 s，命中前缀快照 2.94 s |
| T1 决策（depth 1） | 简单二选一 | 1–2 s | smoke 1.65–1.92 s；会话 392/436 token 命中快照 4.11/3.08 s |
| 视觉题（截图菜单） | 极低频 | 10–20 s | 常驻视觉进程：v01→A、v02→B（首轮 22.6 / 18.8 s，热态 10.4 / 15.1 s @depth1）；daemon 默认 1 帧 / 每帧 360 图像 token / 宽 ≤1280、高 ≤720，并在有 CUDA/Vulkan 构建时默认启用 GPU 视觉塔（优先 CUDA：稳态 encode 0.68 / 1.27 s、塔初始化约 16 s 一次性；Vulkan 热态 8.2 / 13.9 s，512 档 5.5 / 14.1 s；CPU 回退 10.4 / 15.1 s）；`--vision-max-side 512` 热态 6.0 / 15.5 s，`256` 热态 3.9 / 13.4 s；**不进关键路径**，可后台预算 |
| T2 深思/长上下文 | 低频异步，不阻塞游戏循环 | 分钟级 | 8k≈150 s、16k≈250 s、32k≈625 s（实测，18–20 ms/token）；结果写回 digest |

游戏节奏建议：决策请求与执行并行——模型在想下一步时，T0 层继续当前脚本动作（如走位/等待），拿到结果后在下一个安全点切换动作。

## 7. 失败处理与降级

| 场景 | 处理 |
|---|---|
| daemon 未启动 / 连接被拒 | Client 重试 2 次（0.5 s/1.0 s 退避），失败后走本地 fallback 策略并记 `error` |
| 请求超时（默认 180 s，可调） | 同上；超时多为冷启动缺页/首次视觉加载，下一次会变快 |
| HTTP 400（坏请求/选项不合法） | 不重试，写日志并修正适配器 |
| 并发请求 | 服务端排队（RLock），客户端侧本身串行 |
| 选择不在选项内（异常） | 取最高概率合法项（由 DecisionRuntime 保证） |
| 停滞 | StallGuard 注入反思事件 → 再决策；连续停滞 → reset session / 换策略 |
| 会话泄漏 | `--session-idle 3600` 空闲自动过期；`/session/reset` 手动清 |
| 视觉题太慢 | 只在静态界面用；daemon 默认已按 360 图像 token 缩放并缓存（同一内容+参数直接复用）；还慢可调小 `--vision-image-tokens` 或加 `--vision-max-side 512` / 256；视觉塔默认用 GPU（存在 `-Cuda` 或 `-Vulkan` 构建时，优先 CUDA），都没有时自动 CPU 回退 |

## 8. 设计取舍（为什么不做成聊天式 Agent）

| 维度 | 通用聊天式游戏 Agent | 本方案（APUS-Reflex4） |
|---|---|---|
| 模型接口 | OpenAI 兼容 chat，输出自由文本动作再解析 | 官方 decision schema：给定选项集打分选 `option_id`，无文本解析 |
| 上下文 | 长上下文常驻会话，全历史重放 + 摘要 | 短 state（digest+recent 硬上限）+ 会话前缀快照复用稳定前缀；大窗口只给异步深思 |
| 调用节奏 | 逐帧抓屏→请求→执行 | **事件驱动**（选项出现/卡住/定时），帧循环不经过模型 |
| 视觉 | 每帧截图进模型 | 图像题首轮 19–23 s / 热态 10–15 s（daemon 默认每帧 360 图像 token、宽高 ≤1280×720，视觉塔优先 GPU，解码器常驻 CPU），只用于静态界面且后台化 |
| 记忆 | 滑动历史/摘要 | 结构化 digest(fact) + recent 环形(event) + 自动记选择，客户端报短句 |
| 并发 | 单请求，其余 409 | 单请求串行排队（RLock），同一模型实例 |

保留的通用概念：server 持有模型/会话、client 抓屏/键鼠、pacing、stall guard、step_log、重试退避、空闲超时——全部在本仓库的 `apus_daemon.py` / `game_client.py` 中重新实现。

## 9. 接入真实游戏

**内置真实窗口模式（无需写代码）**：`scripts/game_client.py` 不带 `--demo` 时使用 `WindowGameAdapter`，只依赖标准库 ctypes（`scripts/windows_game.py`）：

- 选窗：`--list-windows` 列出可见窗口（`hwnd pid process WxH title`）；`--process-name`（可省略 `.exe`）、`--window-title`（子串，大小写不敏感）、`--window-id`（十进制或 `0x`）精确指定；都不给时取当前前台窗口；多个匹配会列出候选并要求用 `--window-id`。
- 截帧：默认 GDI 截取客户区（`--capture-region client|window|monitor`，`--capture-method screen|print`；`print` 用 `PrintWindow(PW_RENDERFULLCONTENT)` 处理被遮挡/独显窗口），PNG（`--jpeg-quality >0` 改 JPEG）后 base64 内联随 `/session/decide` 发送；`--frames 6` 每 200 ms 截一帧（`--frame-interval-ms`），服务端需 `--vision-frames 6`。
- 动作：`scripts/game_actions.json` 定义 `question` / `state` / `actions`（每个 action 一个中文 `label` 加键鼠字段）以及 `games.<profile>` 覆盖（`--game <profile>`）；选项 label 就是动作 label，模型选中的 option id 映射回对应动作。
- 执行：`keys`（字符串或列表，如 `"w"`、`"shift+w"`，可加 `hold_ms`）、`mouse: [dx, dy]`（相对移动，按截图像素数并换算 DPI 缩放）、`click: left|right|middle` 配 `at: [fx, fy]`（相对截帧 0–1 坐标）或 `screen: [x, y]`（`count` 双击、`click_hold_ms`）、`wheel`、`wait_ms`。键鼠通过 `SendInput` 注入物理扫键码，鼠标相对移动是相对位移（会受 Windows「提高指针精确度」影响）。
- 安全：`--start-delay`（默认 5 s）倒计时后激活窗口，激活失败会提示 10 s 内手动 Alt+Tab 切换；每步执行前检查窗口存在且在前台，失焦即中断；**Ctrl+F12**（或 Ctrl+C）急停并释放所有按下的键和鼠标键；`--dry-run` 只截帧请求不注入输入；`--steps 0` 无限运行直到急停。
- 默认动作表是通用示例（WASD、转视角、点击三分位、空格/回车/F/Esc、等待），请按具体游戏改 `actions` 或写 `games.<profile>`：

```json
{
  "question": "观察当前游戏画面，下一步最应该执行哪个动作？",
  "state": "你在操作一台 Windows PC 上的游戏。每步只能选择一个动作，动作执行后会重新截取游戏窗口画面再决策。",
  "actions": [
    {"label": "向前移动（按住 W 约 0.8 秒）", "keys": ["w"], "hold_ms": 800},
    {"label": "点击画面中央", "click": "left", "at": [0.5, 0.5]},
    {"label": "原地等待 0.5 秒", "wait_ms": 500}
  ],
  "games": {}
}
```

**自定义适配器**：实现 `GameAdapter` 三个方法即可（见 `scripts/game_client.py` 的 `DemoGameAdapter` 与 `WindowGameAdapter`）：

```python
initial_observation() -> list[(kind, text)]      # kind: "event" | "fact"
decision()            -> {"question", "options", "kind", "option_ids"?}
execute(selected_id)  -> {"events": [(kind, text), ...], "progress": bool, "done": bool, "snapshot": str}
```

实践建议：
- 触发：用菜单模板匹配/OCR/游戏日志判定「出现选择」，不要逐帧问模型；跑图靠本地脚本或寻路。
- 动作白名单：`execute` 只接受适配器预先定义好的抽象动作 id（`"craft" / "buy" / "go_north" / "flee"` …），模型选的是 id 而不是自由文本。
- 抓屏与输入：可直接复用 `scripts/windows_game.py`（纯 ctypes，GDI `BitBlt` 截屏 + `SendInput` 扫键码键鼠 + Ctrl+F12 急停）；需要独占/反截屏保护的游戏可换 mss/dxcam 或 Interception。相对鼠标位移受系统指针加速影响，建议按 Lumine2 客户端一样关闭 Windows「提高指针精确度」。
- 每个适配器自带 `snapshot()` 摘要（一行「位置/血量/背包/目标」），作为事实写进 digest，保持 state 短。

## 10. 运行

以下命令均从仓库根目录执行（先完成 [WINDOWS-SETUP.md](WINDOWS-SETUP.md) 的 setup/build）：

```powershell
$py = '.build\venv\Scripts\python.exe'

# 1) 启动服务端（常驻；默认 127.0.0.1:8765，Q4_K_M，12 线程，depth 3，n_ctx 4096；前缀快照默认开）
& $py scripts\apus_daemon.py --port 8765 --threads 12 --depth 3 --n-ctx 4096
#    游戏快路径建议加会话上限：--max-recent 8 --max-digest 8 --max-state-chars 300
#    前缀快照控制：--prefix-min 32 --prefix-slots 8；关闭：--no-prefix-cache
#    默认视觉：1 帧 / 每帧 360 图像 token / 宽 ≤1280、高 ≤720 / GPU 视觉塔（存在 CUDA 构建优先，其次 Vulkan）
#      关闭 GPU：--no-vision-gpu；图像 token 预算：--vision-image-tokens；尺寸上限：--vision-max-width/--vision-max-height
#      额外最长边上限：--vision-max-side（默认 0）；六帧片段：--vision-frames 6
#    指定 exe：--exe .build\build-cuda\bin\cpp_vision_t_cuda.exe（优先）、.build\build-vulkan\bin\cpp_vision_t_vk.exe（或 CPU 版 .build\build-static\bin\cpp_vision_t.exe）

# 2) 健康检查与预热
curl.exe -s http://127.0.0.1:8765/health
curl.exe -s -X POST http://127.0.0.1:8765/warmup -H "Content-Type: application/json" -d "{}"

# 3) 无游戏跑 Demo（内置小游戏，4 步通关，写步骤日志到 logs/demo_run.jsonl）
& $py scripts\game_client.py --demo --steps 8 --interval 0 --log logs\demo_run.jsonl

# 4) 真实游戏窗口（先列窗口确认进程名/标题；Ctrl+F12 急停，--dry-run 只截帧不输入）
& $py scripts\game_client.py --list-windows
& $py scripts\game_client.py --process-name Game.exe --steps 0 --interval 0 --log logs\game_run.jsonl
#    其它常用参数：--window-id 0x... / --window-title ... / --game <profile> / --frames 6 / --capture-method print / --dry-run
```

## 11. Demo 与多步会话实测

**Demo（Q4_K_M，12 线程，depth 3，`--max-recent 8 --max-digest 8 --max-state-chars 300`，前缀快照默认开启）**：

- 4 步通关（第 4 步 `done=true`，未用满 8 步）：推开大门(5.01 s) → 拿铜钥匙(3.83 s) → 开宝库门(4.44 s) → 拿走宝石(2.94 s)，总 16.38 s，置信度 0.9983–0.9994。
- 第 4 步命中前缀快照（复用 128 token，只 decode 165 token）；同配置 `--no-prefix-cache` 时第 4 步 4.72–5.01 s（293 token）。
- 此前用 `--max-recent 6 --max-digest 6 --max-state-chars 300` 的 4 步实测：6.49 / 4.17 / 4.58 / 4.73 s，总 20.08 s；recent 环在第 4 步回绕导致公共前缀不足 128 token，自动回退全量 prefill（结果一致）。
- `/session/observe` / `/session/decide` / `/session/state` / `/session/reset` 均验证通过：t1「应该买下铁剑吗？」→ 选 0（买下铁剑），150 token → 2.94–2.97 s；state 文本按 digest+recent+自动决策记录组装；坏 JSON→400，未知 session→404；`/session/decide` 的 `timing_ms` 含 `reused_tokens` / `decoded_tokens` / `prefix_action`，会话摘要含 `cache{slot,snap_pos}`。
- 单次耗时几乎完全由本轮实际 decode 的 token 数决定：全量 174–350 token ≈ 5–6.5 s，命中快照后 136–180 token ≈ 3.1–4.1 s。

**多步会话对照（depth 1，阶梯追加状态）**：

| prompt token | 无快照 | 快照缓存 | 复用 / decode |
|---|---|---|---|
| 304 | 6.55 s | 6.71 s | 0 / 304（首次） |
| 348 | 5.16 s | 5.43 s | 0 / 348（存 128 快照） |
| 392 | 5.85 s | 4.11 s | 256 / 136 |
| 436 | 6.51 s | 3.08 s | 256 / 180 |

**数值一致性**：合成长前缀序列上，缓存路径与冷启动全量 prefill 的 hidden states `max_abs = 0.0`、决策概率差 `0.0`；选择完全一致。

## 12. 优化现状与未做的可选项

已实现：

- **多步会话前缀状态快照**：serve op0–op4 + daemon 每会话 slot（batch 对齐、逐位一致、LRU 淘汰）；见 §4.4 与 [PERFORMANCE.md](PERFORMANCE.md) §8。
- **常驻视觉服务 + 服务端归一化**：serve op5 复用缓存的视觉塔（原分辨率首轮 22.6 / 18.8 s，热态 10.4 / 15.1 s）；daemon 默认按每帧 360 图像 token、宽 ≤1280、高 ≤720 缩放并缓存（320×240 等极小图会被官方最小网格放大到 352×224 一档）；`--vision-max-side` 仍支持 512（热态 v01 6.0 s）与 256（直接生成官方最小网格 352×224；热态 3.9 / 13.4 s，首轮 11.3 / 17.5 s）；降帧不可行（官方只允许 1 或 6 帧，daemon 默认 `--vision-frames 1`）。
- **GPU 视觉塔（daemon 默认开启，可关闭；优先 CUDA）**：`scripts/build.ps1 -Cuda`（优先）或 `-Vulkan` 构建后，daemon 自动按 CUDA → Vulkan 选用并在 `--vision-gpu` 默认开的情况下把视觉塔放到 GPU；CUDA 视觉塔稳态 encode 0.68 / 1.27 s（v01 / v02），首次 `tower_init` 约 16 s 为一次性开销；Vulkan 视觉塔 encode 2.47 → 0.36 s（v01）/ 3.12 → 1.01 s（v02），热态 10.4 → 8.2 s（v01）/ 15.1 → 13.9 s（v02），512 档 6.0 → 5.5 s；解码器仍固定在 CPU（Vulkan 构建文本输出逐位一致；CUDA 构建用 MSVC 编译，文本概率与 MinGW 静态版不逐位一致），视觉塔输出与 CPU 非逐位一致（选择一致，概率差 ≤1.4pp）；离线 `apus_fast.py` 仍需显式传 `--vision-gpu` 与 `--exe`；见 [PERFORMANCE.md](PERFORMANCE.md) §7。

评估后不做：

- **GPU（8 GB）权重 offload（Vulkan / CUDA）**：瓶颈是每 token 的 1.7–1.9 GiB 权重带宽；8 GB 只放得下 ~11 层 + output，实测 Vulkan 12 层热页仅快 13–19%，启动多 8–20 s，首次新长度更慢；CUDA 13.5 部分/混合 offload 同场实测无稳定收益、quick 反而慢约 25–40%。详见 [PERFORMANCE.md](PERFORMANCE.md) §7。
- **8 线程 + Q3R**：同口径两轮 quick，8 线程比 12 线程慢约 20–25%；默认维持 12 线程。
- **更细粒度的快照点**：该模型对 batch 切分敏感，非 128 对齐的快照会带来概率级浮点漂移；为保持与全量 prefill 逐位一致，快照只落在 `APUS_BATCH` 的整数倍。
