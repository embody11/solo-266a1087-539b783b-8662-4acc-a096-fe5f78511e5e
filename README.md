# Speculative Decoding Trial（投机解码试跑服务）

FastAPI + NumPy 实现的投机解码（draft–verify）试跑接口：小模型先拟一段续写，
目标模型一次 NumPy 调用批量核验多个位置；输出与目标模型逐 token 贪心解码完全一致。

## 实现

### 目录结构

```
app/
  models.py     # 两套固定权重小模型 + 启动补表（校验/原子写/flock 锁）+ 目标模型批量核验
  decoding.py   # 投机解码主循环 + 贪心参照解码
  schemas.py    # 请求/响应模型（Pydantic）
  main.py       # FastAPI 入口与路由（补表失败即中止启动）
scripts/generate_weights.py   # 由固定种子生成两套权重表
scripts/demo_requests.sh      # 摘要查询与补全调用的演示请求
weights/        # 已生成并随仓库提交的固定权重（.npy）
tests/          # 解码/API 测试 + 启动补表测试（test_weights_repair.py）
Dockerfile, docker-compose.yml
```

### 两套固定权重的小模型

| 模型 | 类型 | 权重 | 说明 |
|---|---|---|---|
| `draft-bigram` | bigram 表 | `weights/draft_bigram.npy`（66） | 只看最后一个 token，自回归起草候选 |
| `target-trigram` | trigram 表 | `weights/target_trigram.npy`（66×66） | 看最后两个 token，其贪心输出即基准真值 |

- 词表：常规 token `0..63`，`EOS=64`，`BOS=65`（仅作上下文填充，不生成）。
- 权重由固定种子 `20240521` 确定性生成（`scripts/generate_weights.py`），
  已提交到 `weights/`。

### 启动补表（权重自愈）

新实例把 `WEIGHTS_DIR` 挂回旧卷时，可能遇到缺失或写入中断而截断的
`.npy`。启动流程（`app/models.py::ensure_weights`）按以下规则处理：

1. **逐表校验**：用期望形状（draft `(66,)`、target `(66,66)`）与 dtype
   （`uint8`）校验每张表；缺失、`np.load` 失败（截断/坏头）或布局不符都
   判定为损坏。
2. **完好表逐字节保留**：校验通过的表**绝不会被重写**（inode 不变），
   即使另一张表需要补写。因此只缺草稿表时，新实例沿用卷上原目标表，
   贪心补全与使用该表的旧实例完全一致。
3. **按原种子补写缺失/截断表**：补写只针对损坏的表，内容与
   `build_tables(WEIGHTS_SEED)` 完全一致；写入走“临时文件 + `fsync` +
   `os.replace` 原子改名”，写入中断也只会留下 `*.tmp`，下次启动在锁内清理，
   不会出现半截正式文件。
4. **跨实例互斥锁**：共享一卷的多个实例并发启动时，通过卷上
   `.weights.lock` 的 `flock` 排他锁串行化补表；等锁的实例拿到锁后重新
   校验，只补仍损坏的表。因此任何实例都只加载完整文件，就绪后
   `GET /v1/models` 中两张表的形状与 SHA-256 在所有实例间一致。
5. **补写失败即中止启动**：只读挂载、I/O 错误等导致补表无法完成时抛出
   `WeightError`，错误信息列出受影响的表文件名，FastAPI lifespan 让启动
   失败（进程非零退出、不监听端口、不留半成品文件）；故障解除后可用
   **同一卷**直接重启恢复。
6. **两表齐备即只读可用**：两张表都完好时走快速路径，不创建锁文件、不
   打开任何文件用于写入，因此 `:ro` 只读挂载也能正常服务。
- 目标表约 85% 的上下文与草稿表一致、15% 为上下文相关的“覆盖”项，
  因此草稿经常整轮命中、也会中途分歧；词表中访问频率最高的 2 个 token
  被设置为 EOS 前驱（其后必接 EOS），保证轨迹能以较高概率自然终止。

### 每轮流程（`speculative_decode`）

1. **起草**：草稿模型自回归生成至多 `max_positions_per_round`（γ）个候选
   （受剩余长度预算约束；草稿若产出 EOS 则提前停止）。
2. **批量核验**：目标模型用**一次** NumPy 向量化调用
   （`TargetModel.batch_next`，对 trigram 表做一次花式索引）算出
   `k+1` 个位置的预测。位置 `i` 的预测只依赖已确认前缀和该位置之前的候选
   （`tests/test_decoding.py::test_verification_is_causal` 强制该性质）。
3. **接受/纠正**：保留首个不一致位置之前的吻合 token，接上目标模型在该位置
   的预测，丢弃后续候选；若全部吻合，则额外“白捡”目标模型的下一个预测
   （bonus token，不超长度上限时）。
4. 从已确认序列继续下一轮；遇 EOS 或达到长度上限即停。

由于每个发出的 token 都是目标模型在给定前缀下的贪心预测，
输出与目标模型逐 token 贪心解码**逐 token 一致**（测试强制，见下）。

### 指标口径

- `num_target_model_calls`：目标模型调用次数 = 轮数 R。
- `total_verified_positions`：实际核验的位置总数 = 各轮候选位置数之和
  （每轮 ≤ γ，可能因长度预算或草稿提前出 EOS 而更少）。
- 对比贪心解码（N 个 token 需 N 次调用、算 N 个位置）：
  - 少调模型：`N - R` 次；
  - 多算位置：`total_verified_positions + R - N`
    （每轮目标模型实际算 `k+1` 个位置：被否决的候选与被丢弃的 bonus 位置即浪费）。

## 运行

### 本地

```bash
pip install -r requirements.txt
python scripts/generate_weights.py   # 权重已随仓库提交，此步可选
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
# 两个实例共享同一个命名卷 model-weights 并并发启动（端口 8000 / 8001）
docker compose up --build
# 服务监听 http://127.0.0.1:8000 与 http://127.0.0.1:8001 ，文档见 /docs

# 第三个实例以只读方式挂载同一卷（两表齐备时无需补表）
docker compose --profile readonly up
# 只读实例监听 http://127.0.0.1:8002
```

compose 服务通过 `WEIGHTS_DIR=/srv/weights` 指向共享权重卷。卷首次挂载时
由镜像内随附的权重初始化（目录属主为非 root 用户 `appuser`），之后卷独立
于容器存活、可重新挂载；并发启动的补表由卷上 `.weights.lock` 串行化，
并配置了 `/health` 健康检查。

### 演示请求

```bash
# 对运行中的服务依次查询健康探针、/v1/models 摘要并调用两种补全
scripts/demo_requests.sh http://127.0.0.1:8000
```

## API

### `POST /v1/speculative-decode`

请求体：

| 字段 | 类型 | 约束 | 含义 |
|---|---|---|---|
| `prompt_token_ids` | `int[]` | 0≤id≤64，≤1024 个 | 提示词 token ID |
| `max_new_tokens` | `int` | 0..512 | 生成长度上限 |
| `max_positions_per_round` | `int` | 1..64 | 每轮最多核验的位置数（γ） |

响应：`token_ids`（生成的 token，含结尾的 EOS）、`num_tokens`、`stop_reason`
（`eos` / `max_new_tokens`）、`num_target_model_calls`、
`total_verified_positions`、`num_draft_model_calls`、`rounds`（逐轮轨迹：
起草 token、接受数、实际追加 token、本轮核验位置数）。

### `POST /v1/greedy-decode`

请求体：`prompt_token_ids`、`max_new_tokens`。仅用目标模型逐 token 贪心解码，
返回 `token_ids` 与 `num_target_model_calls`，作为对照基准。

### `GET /v1/models` / `GET /health`

返回两套模型的形状、参数个数、权重文件与 SHA-256（证明权重固定）/ 存活探针。

### 请求示例

```bash
# 投机解码：提示词 [0]，γ=4，上限 32
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32,"max_positions_per_round":4}'

# 贪心对照
curl -s -X POST http://127.0.0.1:8000/v1/greedy-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32}'

# 长度上限示例
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0,1],"max_new_tokens":12,"max_positions_per_round":4}'
```

## 验证

### 自动化测试（54 项，全部通过）

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
# 54 passed
```

`tests/test_weights_repair.py`（16 项）专门覆盖启动补表：

- 只缺草稿表 / 只缺目标表：另一张完好表**字节与 inode 均不变**，补出的表
  与种子产物一致；自定义内容的完好表不会被种子结果覆盖。
- 截断文件（draft 截半、target 截到 200/300 字节）、错误形状文件均可自愈，
  且不残留 `*.tmp`；补出的两表与随仓库提交的权重哈希相同。
- 只读目录：两表齐备时正常加载且不产生锁文件；需要补表时抛出
  `WeightError` 且错误信息包含受影响文件名。
- 写入失败（`os.replace` 抛错 / 锁文件无法创建）：报错列出受影响表并中止，
  解除故障后同一卷重启即恢复。
- 8 个并发线程对空卷同时启动：补表只发生一次，全部加载到哈希相同的表；
  6 个并发线程面对截断 target，全部恢复成功。
- API 层：补写失败时 TestClient 的 lifespan 直接抛出，服务不会就绪。

### 端到端自测（真实 uvicorn 多进程，全部通过）

用 `scripts/` 外的临时驱动脚本启动多个真实 uvicorn 进程共享一个
`WEIGHTS_DIR` 卷，实测四个场景：

| 场景 | 实测结果 |
|---|---|
| 4 实例并发启动、草稿表缺失 | 全部健康；`/v1/models` 两表哈希四实例一致且等于种子哈希；目标表文件哈希启动前后不变；同一提示的投机补全四实例一致且与贪心一致；无 `*.tmp` 残留 |
| 3 实例并发启动、目标表截断 + 残留 `.tmp` | 全部健康且哈希一致；残留临时文件被清理 |
| 只读卷且缺草稿表（补写失败） | 进程非零退出、不监听端口；日志含 `WeightError` 与受影响文件名 `draft_bigram.npy`；无半成品文件；恢复写权限后用同一卷重启成功并提供正确权重 |
| 两表齐备的只读卷 | 正常服务，可查询摘要与补全；不创建 `.weights.lock` |

原 38 项解码正确性测试要点：

- `test_batch_next_matches_sequential_next`：批量核验的每个位置 ==
  目标模型顺序单步预测（批量调用不多看任何未来 token）。
- `test_verification_is_causal`：改动第 `j` 个候选，≤ `j` 位置的预测不变。
- `test_speculative_matches_greedy`：240 组随机提示词 × γ∈{1,2,4,8} ×
  上限∈{1,5,16,33,64}，投机输出与逐 token 贪心完全一致（含停止原因）。
- `test_full_match_round_occurs` / `test_mid_round_divergence_occurs`：
  整轮吻合（4/4 接受 + bonus）与中途分歧（保留前缀、接目标预测、丢弃后续）
  两种情形都真实出现。
- `test_stops_at_eos` / `test_stops_at_length_cap` /
  `test_zero_max_new_tokens`：两种停止条件与边界。
- `test_metrics_are_consistent`：调用数 = 轮数、核验位置数逐轮求和一致、
  投机调用数 ≤ 贪心调用数。
- `test_weights_are_deterministic`：同种子重建权重完全一致。

### 实测（本地 uvicorn 实跑）

**EOS 结束**（`prompt=[0], γ=4, max_new=32`）——同一轮轨迹里同时可见
中途分歧（round 0）与整轮吻合（round 1、2）：

```
投机: tokens=[55,1,9,48,38,37,19,15,35,16,7,49,27,62,64]
      stop=eos  目标模型调用=4  核验位置=15
      round0 起草[55,22,45,47] 接受1 → 追加[55,1]      # 中途分歧：接目标预测，丢弃 22,45,47
      round1 起草[9,48,38,37]  接受4 → 追加[...,19]    # 整轮吻合 + bonus
      round2 起草[15,35,16,7]  接受4 → 追加[...,49]    # 整轮吻合 + bonus
      round3 起草[27,62,64]    接受3 → 追加[27,62,64]  # 草稿提前出 EOS，全接受后停止
贪心: tokens 完全相同，目标模型调用=15
→ 少调 11 次模型（15→4），多算 15+4-15=4 个位置
```

**长度上限**（`prompt=[0,1], γ=4, max_new=12`）：

```
投机: tokens=[9,48,38,37,19,15,35,16,7,49,27,62]
      stop=max_new_tokens  目标模型调用=3  核验位置=10
      round2 起草[27,62]（受剩余预算约束只核验 2 位），接受 2，无预算追加 bonus
贪心: tokens 完全相同，目标模型调用=12
→ 少调 9 次模型（12→3），多算 10+3-12=1 个位置
```

权重哈希（`GET /v1/models` 实测）：

```
draft_bigram.npy    d97829d1ea9bd762429cdb3f8711fe678274ad4ef1b25d99f38160d2c7ff5a1c
target_trigram.npy  79dbd69e59ca03296a5e45ea02d813954f95eaa9961a28f282ec79144c14a301
```

### 环境说明

- 本机以 Python 3.11 + 锁定依赖（装在项目本地目录，未改系统环境）实测：
  54 项 pytest 全过；并用真实 uvicorn 多进程模拟多实例共享一卷，完成并发
  启动、截断恢复、补写失败后同卷重启、只读挂载四类端到端自测（见上表）。
- 当前环境无 Docker 守护进程，`docker compose up --build` 未实际执行；
  Dockerfile/compose 已静态核对（YAML 语法、路径、端口、健康检查、非 root
  运行、weights 目录属主、共享卷与只读 profile），应用代码与锁定依赖和本地
  实测一致。

## 待完成

- [ ] 在有 Docker 的环境实际执行 `docker compose up --build`（含
      `--profile readonly`）并复跑 `scripts/demo_requests.sh`。
- [ ] 核验目前只支持贪心（确定性接受规则）；采样场景需按投机采样
      （Leviathan et al.）的接受/重采样公式扩展。
- [ ] 目标模型为查表式 trigram；接入真实 Transformer 时，`batch_next`
      需换成带因果掩码的一次前向（接口已按此语义设计）。
- [ ] 单请求串行解码；未做跨请求批处理、KV 缓存、并发限流与鉴权。
- [ ] 指标仅为单次响应内统计；未暴露 Prometheus 等聚合指标端点。
- [ ] 词表 65、γ≤64、上限 512 均为试跑量级，未做压测与调优。
- [ ] 补表锁为 Linux/macOS 的 `flock`；在不支持 flock 的网络文件系统上
      需替换为锁服务或原子 rename 互斥方案。
