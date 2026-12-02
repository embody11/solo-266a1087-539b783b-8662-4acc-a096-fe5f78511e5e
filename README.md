# Speculative Decoding Trial（投机解码试跑服务）

FastAPI + NumPy 实现的投机解码（draft–verify）试跑接口：小模型先拟一段续写，
目标模型一次 NumPy 调用批量核验多个位置；输出与目标模型逐 token 贪心解码完全一致。

## 实现

### 目录结构

```
app/
  models.py     # 两套固定权重小模型 + 目标模型的批量核验
  decoding.py   # 投机解码主循环 + 贪心参照解码
  schemas.py    # 请求/响应模型（Pydantic）
  main.py       # FastAPI 入口与路由
scripts/generate_weights.py   # 由固定种子生成两套权重表
weights/        # 已生成并随仓库提交的固定权重（.npy）
tests/          # 正确性与 API 测试
Dockerfile, docker-compose.yml
```

### 两套固定权重的小模型

| 模型 | 类型 | 权重 | 说明 |
|---|---|---|---|
| `draft-bigram` | bigram 表 | `weights/draft_bigram.npy`（66） | 只看最后一个 token，自回归起草候选 |
| `target-trigram` | trigram 表 | `weights/target_trigram.npy`（66×66） | 看最后两个 token，其贪心输出即基准真值 |

- 词表：常规 token `0..63`，`EOS=64`，`BOS=65`（仅作上下文填充，不生成）。
- 权重由固定种子 `20240521` 确定性生成（`scripts/generate_weights.py`），
  已提交到 `weights/`；服务启动时若缺失会按同一种子重建（哈希不变，见下）。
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
docker compose up --build
# 服务监听 http://127.0.0.1:8000 ，文档见 /docs
```

compose 服务通过 `WEIGHTS_DIR=/srv/weights` 指向镜像内提交的权重，
并配置了 `/health` 健康检查。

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

### 自动化测试（38 项，全部通过）

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
# 38 passed
```

要点：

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

- 本仓库交付前在本机以 Python 3.11 + 上述锁定依赖实测通过（uvicorn 实跑 + curl）。
- 交付环境无 Docker 守护进程，`docker compose up --build` 未实际执行；
  Dockerfile/compose 已经静态核对（路径、端口、健康检查、非 root 运行、
  权重随镜像 COPY），且应用代码、权重与锁定依赖与本地实测完全一致。

## 待完成

- [ ] 在有 Docker 的环境实际执行 `docker compose up --build` 并复跑上述 curl 验证。
- [ ] 核验目前只支持贪心（确定性接受规则）；采样场景需按投机采样
      （Leviathan et al.）的接受/重采样公式扩展。
- [ ] 目标模型为查表式 trigram；接入真实 Transformer 时，`batch_next`
      需换成带因果掩码的一次前向（接口已按此语义设计）。
- [ ] 单请求串行解码；未做跨请求批处理、KV 缓存、并发限流与鉴权。
- [ ] 指标仅为单次响应内统计；未暴露 Prometheus 等聚合指标端点。
- [ ] 词表 65、γ≤64、上限 512 均为试跑量级，未做压测与调优。
