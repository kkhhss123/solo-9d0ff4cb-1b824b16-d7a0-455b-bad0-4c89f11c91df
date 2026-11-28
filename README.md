# Resumable Token Inference

单进程 FastAPI 推理服务，内置一个小模型（词级 bigram 马尔可夫链，无需外部权重），
支持**断线重连后续传**：每次读取都从首个未确认词元开始按序返回，客户端按序号累计确认。

## 快速开始

```bash
docker compose up --build
# 打开 http://localhost:8000/docs  （Swagger UI 交互演示）
```

本地开发（不用 Docker）：

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
# 测试：.venv/bin/python -m pytest
# 演示：python3 examples/reconnect_demo.py
```

## 协议

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/generations` | 创建会话（幂等）。客户端可自带 `request_id`；同 id 同参数重复创建返回原会话（重连重挂），同 id 不同参数返回 409 |
| GET | `/v1/generations/{id}` | 查看进度：`generated_seq / returned_seq / acked_seq / unacked / status`，并始终携带**当前** `max_tokens` |
| GET | `/v1/generations/{id}/tokens?wait=N` | 从**首个未确认词元**开始按序返回；`wait>0` 时长轮询 |
| POST | `/v1/generations/{id}/ack` | 累计确认 `{upto_seq}`；重复/过期确认是幂等 no-op；越过已返回范围返回 409 |
| POST | `/v1/generations/{id}/limit` | **运行中调整词元上限** `{max_tokens}`，取值范围与创建接口一致（`>=1` 且不超过 `MAX_TOKENS_CAP`） |
| DELETE | `/v1/generations/{id}` | 取消会话 |

### 序号与确认语义

- 词元序号从 1 开始；服务端为每个会话维护：
  `acked_seq ≤ returned_seq ≤ generated_seq ≤ max_tokens`
- **读**：返回 `[acked_seq+1, generated_seq]`，并把 `returned_seq` 推进到 `generated_seq`。
  未确认的词元会在下次读取时原样重发 —— 这就是断线重连的恢复机制。
- **确认**：`upto_seq ≤ acked_seq` → 200 no-op（沿用当前进度）；
  `acked_seq < upto_seq ≤ returned_seq` → 推进；
  `upto_seq > returned_seq` → 409 拒绝。
- **窗口**：每条请求的未确认词元上限 `max_unacked`（默认 `DEFAULT_WINDOW=16`）。
  未确认数达到上限 → 该请求状态变为 `paused`，生成挂起；确认腾出空间后自动从暂停处继续。
  每条请求一个独立的 asyncio 任务，暂停互不影响。

### 运行中调整词元上限

生成进行中可随时 `POST /v1/generations/{id}/limit` 修改 `max_tokens`，取值范围与创建接口
完全一致（`max_tokens >= 1`，且不超过服务端 `MAX_TOKENS_CAP`，越界返回 422）。

- **拒绝下调**：新上限 `< returned_seq` 时返回 `409 limit_below_returned`，
  原上限与全部进度原样保留（响应体回带 `returned_seq` 与当前上限，便于客户端修正）。
- **下调裁剪**：新上限 `>= returned_seq` 时立即生效；超过新上限且**尚未返回**的词元
  立刻从缓冲与后续读取结果中移除（已返回过的词元序号不受影响）。
  下调后若已生成数达到新上限，会话立即变为 `completed`，正在长轮询的读取随即返回。
- **上调续传**：即使会话此前已 `completed`，调高上限也会重新打开并接着生成；
  仍受原 `max_unacked` 确认窗口约束，窗口满时照常 `paused`，确认后继续。
- **并发顺序**：读取与调整共用会话内同一把锁，按各自在服务端实际拿到锁的先后生效，
  不存在“读到半截状态”：调整先生效则读取只看到裁剪后的前缀，读取先生效则
  `returned_seq` 已推进，低于它的下调会被拒绝。
- **等价性**：无论调整多少次（先升后降、反复升降），最终词元内容与序号都与
  “同一提示词一次性直接生成到最终上限”完全一致。实现方式是裁剪时按确定性模型
  重建数据流并重放保留前缀，使 RNG 状态回到与连续生成相同的位置。
- **重连语义**：用同 `request_id` 和**首次创建参数**重新 POST 即重连成功（200），
  响应返回的是**当前**上限；用观察到的当前上限重连同样接受，其余参数组合仍返回 409。

### 典型流程（curl）

```bash
# 1. 创建（窗口 4，上限 12 词元）
curl -X POST localhost:8000/v1/generations -H 'Content-Type: application/json' -d \
  '{"request_id":"demo","prompt":"the system keeps a journal","max_tokens":12,"max_unacked":4}'

# 2. 读取（长轮询 5 秒）；窗口满时只会生成 4 个，状态变为 paused
curl 'localhost:8000/v1/generations/demo/tokens?wait=5'

# 3. 累计确认前 2 个 → 腾出窗口空间 → 自动续生成
curl -X POST localhost:8000/v1/generations/demo/ack -H 'Content-Type: application/json' -d '{"upto_seq":2}'

# 4. 模拟断线重连：不确认直接重读，会从首个未确认词元（seq 3）重发
curl 'localhost:8000/v1/generations/demo/tokens?wait=5'

# 5. 越界确认被拒绝（409）
curl -X POST localhost:8000/v1/generations/demo/ack -H 'Content-Type: application/json' -d '{"upto_seq":99}'
```

### 动态调整上限（curl）

```bash
# 接上例：读到 seq 4 后想缩短摘要
curl -X POST localhost:8000/v1/generations/demo/limit \
  -H 'Content-Type: application/json' -d '{"max_tokens":8}'
# 未返回的超额词元被立即裁剪；已达到 8 则立刻 completed

# 低于已返回序号 -> 409，原上限和进度不变
curl -X POST localhost:8000/v1/generations/demo/limit \
  -H 'Content-Type: application/json' -d '{"max_tokens":3}'

# 调高（即使已完成也能接着生成，仍受原确认窗口限制）
curl -X POST localhost:8000/v1/generations/demo/limit \
  -H 'Content-Type: application/json' -d '{"max_tokens":20}'

# 用首次创建参数重连：200，响应里的 max_tokens 是当前值（20）
curl -X POST localhost:8000/v1/generations -H 'Content-Type: application/json' -d \
  '{"request_id":"demo","prompt":"the system keeps a journal","max_tokens":12,"max_unacked":4}'
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `TOKEN_DELAY_MS` | 100 | 每词元模拟推理耗时，便于观察暂停/恢复 |
| `DEFAULT_WINDOW` | 16 | 默认未确认窗口 |
| `MAX_WINDOW` | 1024 | 窗口硬上限 |
| `MAX_TOKENS_CAP` | 4096 | 单次生成上限硬顶 |
| `MAX_SESSIONS` | 128 | 并发会话上限 |

## 设计说明与已知限制

- **单进程**：uvicorn 单 worker，会话状态全在内存；水平扩展需要把状态外置（如 Redis）。
- **进程重启即丢失会话**：客户端重连时重新 POST 同 `request_id` 会按 201 重建（同参数下行为安全）。
- 已确认的词元仍保留在缓冲中以便审计；生产上可截断 `acked_seq` 之前的缓冲以省内存。
- 会话无 TTL，长期不确认会占槽位；生产上应加空闲回收。
- 内置模型是确定性的教学实现（bigram 马尔可夫链），可整体替换为真实模型，
  只需让 `TokenStream.next_token()` 逐词元产出即可，协议层无需改动。
