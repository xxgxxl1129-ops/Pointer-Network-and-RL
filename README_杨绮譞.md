# Pointer Network 复现指南（5.1 + 5.2）

本文档对应研究计划 **§5.1 Pointer Network** 与 **§5.2 Pointer Network + 神经组合优化强化学习**。

---

# 5.1 Pointer Network 复现指南

在 TSP 上实现 Pointer Network，用参考路径做监督微调（SFT），并比较 **greedy / sampling / beam search** 三种推理策略。

## 环境

```bash
cd /data/jiachenglu/deep_learning/Pointer_Network_RL
pip install -r requirements.txt
# 可选：生成 tsp20 val/test 的 OR-Tools 参考解
pip install ortools
```

依赖：`numpy`、`torch`、`tqdm`；参考解生成可选 `ortools`。

## 目录与职责


| 路径                              | 作用                                                                              |
| ------------------------------- | ------------------------------------------------------------------------------- |
| `models/pointer_network.py`     | LSTM 编解码 + additive pointer attention + visit mask；SFT / greedy / sample / beam |
| `utils/tsp.py`                  | 路径长度、合法性检查、`canonicalize_tour`（消除循环/反向标签歧义）                                     |
| `utils/data.py`                 | 加载 `.npy` 数据；训练时 `shuffle_cities` 打乱城市顺序                                        |
| `utils/eval_decode.py`          | 统一评估 greedy / sample / beam                                                     |
| `dataset/generate_refs.py`      | 2-opt / OR-Tools 生成参考 tour（保存前 canonicalize）                                    |
| `dataset/*.npy`                 | 坐标与参考 tour / 长度                                                                 |
| `train_sft.py`                  | SFT 训练；测试集输出三种解码对比                                                              |
| `eval_checkpoint.py`            | 加载 checkpoint 单独评估（默认仅打印，不写文件）                                                  |
| `tests/test_pointer_network.py` | 5.1 单元测试                                                                        |


## 完成 5.1 的步骤

### 步骤 1：使用准备好的数据

坐标数据已由 `dataset/dataset.ipynb` 生成（`tsp20_train.npy` 等）。

若尚无参考路径，在 `dataset/` 下运行：

```bash
cd dataset
python generate_refs.py
```

脚本会为 train/val/test 生成 `{problem}_{split}_ref_tours.npy` 与 `_ref_lengths.npy`。  
参考 tour 在保存前会经 `canonicalize_tour` 规范化（从城市 0 出发，正向/反向取字典序较小表示）。

### 步骤 2：监督微调（SFT）

```bash
# TSP20，默认 30 epoch，训练时打乱城市顺序
python train_sft.py \
  --problem tsp20 \
  --save-dir checkpoints/sft_tsp20 \
  --epochs 30 \
  --batch-size 128

# TSP50（观察泛化；规模更大可适当减小 batch）
python train_sft.py \
  --problem tsp50 \
  --save-dir checkpoints/sft_tsp50 \
  --epochs 30 \
  --batch-size 64
```

训练过程：

- **损失**：对参考 tour 做 teacher forcing，最大化逐步 log 概率（交叉熵）。
- **验证**：greedy 解码路径长度 + 相对参考解的 optimality gap（%）。
- **测试**：除 TF+greedy 外，自动对比三种解码（见 `test_metrics.json` 中 `decoding` 字段）。

常用参数：


| 参数                                         | 含义                       |
| ------------------------------------------ | ------------------------ |
| `--shuffle-cities` / `--no-shuffle-cities` | 训练集是否随机打乱城市输入顺序（默认开启）    |
| `--hidden-dim`                             | 隐层维度，默认 128              |
| `--test-num-samples`                       | 测试时 sample 解码采样次数，默认 128 |
| `--test-beam-width`                        | 测试时 beam 宽度，默认 5         |


### 步骤 3：评估 checkpoint（三种解码）

```bash
# 仅 greedy
python eval_checkpoint.py \
  --checkpoint checkpoints/sft_tsp20/best.pt \
  --problem tsp20 --split test --decode greedy

# 多次 sampling，取最短路径
python eval_checkpoint.py \
  --checkpoint checkpoints/sft_tsp20/best.pt \
  --problem tsp20 --split test \
  --decode sample --num-samples 128

# beam search
python eval_checkpoint.py \
  --checkpoint checkpoints/sft_tsp20/best.pt \
  --problem tsp20 --split test \
  --decode beam --beam-width 5

# 一次输出三种策略对比（推荐写进实验记录）
python eval_checkpoint.py \
  --checkpoint checkpoints/sft_tsp20/best.pt \
  --problem tsp20 --split test \
  --decode all --num-samples 128 --beam-width 5
```

说明：`eval_checkpoint.py` 默认只打印 JSON；**持久化结果**以 `train_sft.py` 结束时写入的 `test_metrics.json` 为准（见下方「实验结果」）。

### 步骤 4：单元测试

```bash
python tests/test_pointer_network.py
```

覆盖：合法 tour、teacher forcing、路径长度、`canonicalize_tour`、beam search、sample 合法性。

## 实验结果

以下为本机已完成的 SFT 实验（`train_sft.py`，30 epoch，测试集 `split=test`）。  
指标来源：

- TSP20：`checkpoints/sft_tsp20/test_metrics.json`
- TSP50：`checkpoints/sft_tsp50/test_metrics.json`

训练配置：TSP20 `batch_size=128`；TSP50 `batch_size=64`；测试阶段 `sample` 采样 128 次，`beam_width=5`。

### 测试集 optimality gap（%）


| 问题    | 解码         | 平均路径长度 | test gap (%) |
| ----- | ---------- | ------ | ------------ |
| tsp20 | greedy     | 4.035  | **4.51**     |
| tsp20 | sample×128 | 3.865  | **0.11**     |
| tsp20 | beam×5     | 3.898  | **0.96**     |
| tsp50 | greedy     | 6.260  | **8.11**     |
| tsp50 | sample×128 | 5.990  | **3.45**     |
| tsp50 | beam×5     | 6.024  | **4.03**     |


简要结论：

- **TSP50 greedy gap（8.11%）高于 TSP20（4.51%）**，与「规模增大后 Pointer Network 泛化变弱」一致。
- **sample×128 在两个问题上都明显优于 greedy**（tsp20：4.51% → 0.11%；tsp50：8.11% → 3.45%）。
- **beam×5 介于 greedy 与 sample 之间**（tsp20：0.96%；tsp50：4.03%）。

### `checkpoints/sft_tsp20/test_metrics.json`（实测）

```json
{
  "teacher_forcing_greedy": {
    "loss": 0.4846,
    "avg_tour_length": 4.0352,
    "optimality_gap_pct": 4.5109
  },
  "decoding": {
    "greedy": {
      "avg_tour_length": 4.0352,
      "optimality_gap_pct": 4.5109
    },
    "sample": {
      "avg_tour_length": 3.8653,
      "optimality_gap_pct": 0.1110,
      "num_samples": 128
    },
    "beam": {
      "avg_tour_length": 3.8979,
      "optimality_gap_pct": 0.9559,
      "beam_width": 5
    }
  }
}
```

### `checkpoints/sft_tsp50/test_metrics.json`（实测）

```json
{
  "teacher_forcing_greedy": {
    "loss": 0.5160,
    "avg_tour_length": 6.2597,
    "optimality_gap_pct": 8.1065
  },
  "decoding": {
    "greedy": {
      "avg_tour_length": 6.2597,
      "optimality_gap_pct": 8.1065
    },
    "sample": {
      "avg_tour_length": 5.9900,
      "optimality_gap_pct": 3.4499,
      "num_samples": 128
    },
    "beam": {
      "avg_tour_length": 6.0238,
      "optimality_gap_pct": 4.0334,
      "beam_width": 5
    }
  }
}
```

### 产物路径


| 实验        | 目录                       | 主要文件                                         |
| --------- | ------------------------ | -------------------------------------------- |
| TSP20 SFT | `checkpoints/sft_tsp20/` | `best.pt`、`history.json`、`test_metrics.json` |
| TSP50 SFT | `checkpoints/sft_tsp50/` | `best.pt`、`history.json`、`test_metrics.json` |


---

# 5.2 Pointer Network + 强化学习（RL）复现指南

在 5.1 SFT 模型基础上，用 **actor-critic + 策略梯度** 直接优化路径长度（reward = −tour length）。主方案为 **PPO**；**REINFORCE** 与 **RL from scratch** 作为对照。训练结束自动在 test 集上评估 **greedy / sample / beam**；另提供 **Active Search** 在测试时对单实例继续微调。

**前置条件**：先完成 5.1，得到 `checkpoints/sft_tsp20/best.pt` 与 `checkpoints/sft_tsp50/best.pt`。

## 目录与职责（5.2 新增）


| 路径                            | 作用                                                                     |
| ----------------------------- | ---------------------------------------------------------------------- |
| `models/critic.py`            | Critic：编码坐标后预测 tour 长度，作 baseline                                      |
| `models/pointer_network.py`   | Actor：`rollout()`、`evaluate_log_probs()`；采样时对 prob 做 `nan_to_num` 稳定训练 |
| `train_rl.py`                 | RL 微调：PPO / REINFORCE、`--init sft                                      |
| `active_search.py`            | 测试阶段 Active Search：每实例重置权重后 REINFORCE 微调，保留最短 tour                     |
| `patch_decode_metrics.py`     | 为已有 checkpoint 补写三种解码指标到 `test_metrics.json`                           |
| `eval_checkpoint.py`          | 加载 actor 评估；支持 `--decode all`、`--output` 写 JSON                        |
| `tests/test_rl.py`            | RL 单元测试                                                                |
| `tests/test_active_search.py` | Active Search 冒烟测试                                                     |


## 与研究计划 §5.2 的对应关系


| 研究计划条目                               | 本仓库实现                                                         |
| ------------------------------------ | ------------------------------------------------------------- |
| 从 5.1 SFT checkpoint 初始化 actor       | `train_rl.py --init sft --sft-checkpoint ...`                 |
| Actor 采样生成 tour；验证用 greedy           | `rollout(greedy=False)`；`evaluate_greedy()`                   |
| reward R = -\text{length}            | `train_avg_reward = -train_avg_tour_length`（见 `history.json`） |
| advantage A = R - b（critic baseline） | `advantage = critic(coords) - tour_lengths`                   |
| REINFORCE 损失                         | `--algo reinforce`，`reinforce_loss()`                         |
| PPO clipped objective + 旧策略 log prob | `--algo ppo`（默认），`ppo_loss()` + `evaluate_log_probs()`        |
| Critic value loss                    | `F.mse_loss(pred_len, tour_lengths)`                          |
| 梯度裁剪、采样温度、entropy bonus              | `--grad-clip`、`--temperature`、`--entropy-coef`（PPO）           |
| TSP20 / TSP50 RL fine-tuning         | 见下方实验（含 tsp50 REINFORCE / scratch）                            |
| SFT vs SFT+RL vs RL from scratch 对比  | 见「实验结果」对照表                                                    |
| Active search                        | `active_search.py`；结果见 `active_search_test.json`              |
| RL checkpoint 的 sample / beam 对比     | `train_rl.py` 测试阶段自动写入 `test_metrics.json` 的 `decoding` 字段    |


## 完成 5.2 的步骤

### 步骤 1：主实验 — SFT 初始化 + PPO（推荐）

```bash
# TSP20：从 5.1 的 best.pt 继续训练，默认 20 epoch
python train_rl.py \
  --problem tsp20 \
  --init sft \
  --sft-checkpoint checkpoints/sft_tsp20/best.pt \
  --algo ppo \
  --save-dir checkpoints/rl_tsp20_from_sft \
  --epochs 20 \
  --batch-size 128

# TSP50
python train_rl.py \
  --problem tsp50 \
  --init sft \
  --sft-checkpoint checkpoints/sft_tsp50/best.pt \
  --algo ppo \
  --save-dir checkpoints/rl_tsp50_from_sft \
  --epochs 20 \
  --batch-size 64
```

训练过程：

- **采样**：每个 batch 用 `rollout(temperature=1.0)` 随机生成 tour，计算路径长度。
- **优势**：`advantage = critic(坐标) − 实际路径长度`；critic 学习预测路径长度（value loss）。
- **PPO**：保存 rollout 时的 `old_log_probs`，多轮 `ppo_epochs` 更新 clipped policy loss。
- **验证 / 选模**：验证集 **greedy** 路径长度；`best.pt` 保存验证最优的 actor + critic。
- **测试**：结束时在 test 集评估 **greedy + sample×128 + beam×5**，写入 `test_metrics.json`（含 `greedy` 与 `decoding` 字段）。

### 步骤 2：对照 — REINFORCE + critic

```bash
# TSP20
python train_rl.py \
  --problem tsp20 \
  --init sft \
  --sft-checkpoint checkpoints/sft_tsp20/best.pt \
  --algo reinforce \
  --save-dir checkpoints/rl_tsp20_reinforce \
  --epochs 20 \
  --batch-size 128

# TSP50
python train_rl.py \
  --problem tsp50 \
  --init sft \
  --sft-checkpoint checkpoints/sft_tsp50/best.pt \
  --algo reinforce \
  --save-dir checkpoints/rl_tsp50_reinforce \
  --epochs 20 \
  --batch-size 64
```

说明：REINFORCE 分支不使用 entropy bonus（`train_entropy` 为 0）；实现更简单，适合调试。

### 步骤 3：对照 — RL from scratch

```bash
# TSP20
python train_rl.py \
  --problem tsp20 \
  --init scratch \
  --algo ppo \
  --save-dir checkpoints/rl_tsp20_scratch \
  --epochs 20 \
  --batch-size 128

# TSP50
python train_rl.py \
  --problem tsp50 \
  --init scratch \
  --algo ppo \
  --save-dir checkpoints/rl_tsp50_scratch \
  --epochs 20 \
  --batch-size 64
```

用于验证：**无 SFT 时** 初期探索差（tsp20 首 epoch val gap 可达 ~95%），收敛后 test greedy 仍通常劣于 SFT 初始化。

### 步骤 4：评估 RL checkpoint（三种解码）

```bash
# 一次输出 greedy / sample / beam，并保存 JSON
python eval_checkpoint.py \
  --checkpoint checkpoints/rl_tsp20_from_sft/best.pt \
  --problem tsp20 --split test \
  --decode all --num-samples 128 --beam-width 5 \
  --output checkpoints/rl_tsp20_from_sft/decode_eval.json
```

训练结束时的 `test_metrics.json` 已含相同结构的 `decoding` 字段；也可用 `patch_decode_metrics.py` 为旧 checkpoint 补写：

```bash
python patch_decode_metrics.py \
  --checkpoint-dir checkpoints/rl_tsp20_from_sft \
  --problem tsp20
```

### 步骤 5：Active Search（测试时单实例微调）

```bash
python active_search.py \
  --checkpoint checkpoints/sft_tsp20/best.pt \
  --problem tsp20 --split test \
  --n-steps 15 --samples-per-step 8 \
  --output checkpoints/sft_tsp20/active_search_test.json

python active_search.py \
  --checkpoint checkpoints/rl_tsp20_from_sft/best.pt \
  --problem tsp20 --split test \
  --n-steps 15 --samples-per-step 8 \
  --output checkpoints/rl_tsp20_from_sft/active_search_test.json
```

每个 test 实例：从 checkpoint **重置权重** → 若干步采样 + REINFORCE 更新 → 记录搜索过程中最短 tour。默认 100 个 test 实例。

### 步骤 6：单元测试

```bash
python tests/test_rl.py
python tests/test_active_search.py
```

### 常用参数


| 参数                            | 含义                               |
| ----------------------------- | -------------------------------- |
| `--init`                      | `sft`（默认）或 `scratch`             |
| `--algo`                      | `ppo`（默认）或 `reinforce`           |
| `--sft-checkpoint`            | 5.1 的 `best.pt` 路径               |
| `--actor-lr` / `--critic-lr`  | 默认 `1e-4` / `1e-3`               |
| `--temperature`               | 采样温度，默认 `1.0`                    |
| `--ppo-epochs` / `--ppo-clip` | PPO 内层更新轮数与 clip，默认 `4` / `0.2`  |
| `--value-coef`                | Critic MSE 权重，默认 `0.5`           |
| `--entropy-coef`              | PPO 熵正则，默认 `1e-3`（reinforce 不生效） |
| `--grad-clip`                 | 梯度裁剪，默认 `1.0`                    |


## 实验结果

以下为本机已完成的 RL 实验（`train_rl.py`，**20 epoch**，测试集 `split=test`）。指标来自各目录 `test_metrics.json` 与 `active_search_test.json`。

### 1. 主对照：SFT vs SFT+RL vs RL from scratch（greedy）


| 设置                    | 问题    | 平均路径长度 | test gap (%) | 目录                   |
| --------------------- | ----- | ------ | ------------ | -------------------- |
| 仅 SFT                 | tsp20 | 4.035  | **4.51**     | `sft_tsp20`          |
| SFT + PPO             | tsp20 | 4.022  | **4.17**     | `rl_tsp20_from_sft`  |
| SFT + REINFORCE       | tsp20 | 4.009  | **3.84**     | `rl_tsp20_reinforce` |
| RL from scratch + PPO | tsp20 | 4.112  | **6.51**     | `rl_tsp20_scratch`   |
| 仅 SFT                 | tsp50 | 6.260  | **8.11**     | `sft_tsp50`          |
| SFT + PPO             | tsp50 | 6.196  | **7.00**     | `rl_tsp50_from_sft`  |
| SFT + REINFORCE       | tsp50 | 6.251  | **7.96**     | `rl_tsp50_reinforce` |
| RL from scratch + PPO | tsp50 | 6.442  | **11.26**    | `rl_tsp50_scratch`   |


简要结论：

- **SFT 初始化 + RL** 在 tsp20/tsp50 上 greedy gap 多数优于仅 SFT（tsp50 REINFORCE 本次略差于 SFT+PPO，仍优于纯 SFT 的 sample 未比）。
- **RL from scratch** 在 tsp20/tsp50 上均明显差于 SFT 初始化，说明 5.1 预训练对稳定性与最终质量至关重要。
- 训练曲线见各目录 `history.json`（`train_avg_reward`、`val_optimality_gap_pct` 等）。

### 2. RL checkpoint 三种解码（test，sample×128 / beam×5）

**TSP20 — `rl_tsp20_from_sft`（SFT + PPO）**


| 解码         | 平均路径长度 | test gap (%) |
| ---------- | ------ | ------------ |
| greedy     | 4.022  | 4.17         |
| sample×128 | 3.868  | **0.19**     |
| beam×5     | 3.920  | 1.53         |


**TSP20 — `rl_tsp20_reinforce`**


| 解码         | gap (%)  |
| ---------- | -------- |
| greedy     | 3.84     |
| sample×128 | **0.09** |
| beam×5     | 1.38     |


**TSP50 — `rl_tsp50_from_sft`（SFT + PPO）**


| 解码         | gap (%)  |
| ---------- | -------- |
| greedy     | 7.00     |
| sample×128 | **4.04** |
| beam×5     | 5.45     |


**TSP50 — `rl_tsp50_reinforce`**


| 解码         | gap (%)  |
| ---------- | -------- |
| greedy     | 7.96     |
| sample×128 | **3.17** |
| beam×5     | 5.09     |


**TSP50 — `rl_tsp50_scratch`**


| 解码         | gap (%) |
| ---------- | ------- |
| greedy     | 11.26   |
| sample×128 | 7.63    |
| beam×5     | 8.49    |


### 3. Active Search（tsp20 test，15 steps × 8 samples/step）


| checkpoint                  | greedy gap (%) | active search gap (%) | 平均改进（路径长度） |
| --------------------------- | -------------- | --------------------- | ---------- |
| `sft_tsp20/best.pt`         | 4.51           | **0.08**              | 0.171      |
| `rl_tsp20_from_sft/best.pt` | 4.17           | **0.14**              | 0.156      |


Active Search 在不重训全数据集的前提下，通过**单实例微调**显著降低 gap，效果接近 SFT+RL 的 sample×128 解码。

### 训练过程摘录（`rl_tsp20_from_sft/history.json`）


| epoch | train 平均路径长度 | train 平均 reward | val gap (%) |
| ----- | ------------ | --------------- | ----------- |
| 1     | 4.148        | −4.148          | 4.50        |
| 20    | 4.108        | −4.108          | 4.32        |


### `checkpoints/rl_tsp50_reinforce/test_metrics.json`（摘录）

```json
{
  "greedy": { "optimality_gap_pct": 7.9583 },
  "decoding": {
    "sample": { "optimality_gap_pct": 3.1706, "num_samples": 128 },
    "beam": { "optimality_gap_pct": 5.0875, "beam_width": 5 }
  },
  "init": "sft", "algo": "reinforce"
}
```

### `checkpoints/sft_tsp20/active_search_test.json`（摘录）

```json
{
  "optimality_gap_greedy_pct": 4.5109,
  "optimality_gap_active_search_pct": 0.0844,
  "n_steps": 15,
  "samples_per_step": 8
}
```

### 产物路径


| 实验                    | 目录                                | 主要文件                                                                       |
| --------------------- | --------------------------------- | -------------------------------------------------------------------------- |
| TSP20，SFT + PPO       | `checkpoints/rl_tsp20_from_sft/`  | `best.pt`、`history.json`、`test_metrics.json`、`active_search_test.json`（可选） |
| TSP20，SFT + REINFORCE | `checkpoints/rl_tsp20_reinforce/` | 同上                                                                         |
| TSP20，RL from scratch | `checkpoints/rl_tsp20_scratch/`   | 同上                                                                         |
| TSP50，SFT + PPO       | `checkpoints/rl_tsp50_from_sft/`  | 同上                                                                         |
| TSP50，SFT + REINFORCE | `checkpoints/rl_tsp50_reinforce/` | 同上                                                                         |
| TSP50，RL from scratch | `checkpoints/rl_tsp50_scratch/`   | 同上                                                                         |


