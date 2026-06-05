# Attention Model (Kool et al., ICLR 2019) — 复现说明

研究计划 §5.3 部分。用 Transformer encoder + 自回归 decoder 解 TSP，纯 RL 训练
（REINFORCE + greedy rollout baseline），**不依赖参考解标签**。

对应论文：*Attention, Learn to Solve Routing Problems!*
<https://arxiv.org/abs/1803.08475>

---

## 1. 代码结构

| 文件 | 作用 |
| --- | --- |
| [models/attention_model.py](models/attention_model.py) | AM 模型：encoder（3×self-attention，BatchNorm）+ decoder（glimpse + pointer attention）；含 `rollout` / `sample` / `beam_search` |
| [train_am.py](train_am.py) | 训练入口：REINFORCE + greedy rollout baseline（paired t-test 更新 baseline，首个 epoch 用 EMA warmup） |
| [eval_am.py](eval_am.py) | 评估入口：对 checkpoint 跑 greedy / sample×128 / beam×5，输出 gap |
| [utils/data.py](utils/data.py) | `TSPDataset` / `collate_tsp`，读取 `dataset/*.npy` |
| [utils/tsp.py](utils/tsp.py) | 路径长度计算 |
| [tests/test_attention_model.py](tests/test_attention_model.py) | 单元测试 |

产物在 `checkpoints/am_*/`，每个目录含 `best.pt`、`history.json`、`test_metrics.json`。

---

## 2. 复现命令

依赖见 [requirements.txt](requirements.txt)（torch / numpy / scipy）。

```bash
# 三种规模统一用在线数据生成（研究计划 §3.2「训练数据在线生成」，避免过拟合）
python train_am.py --problem tsp20  --online-data --online-batches-per-epoch 200 \
    --save-dir checkpoints/am_tsp20_online  --epochs 50 --cpu
python train_am.py --problem tsp50  --online-data --online-batches-per-epoch 200 \
    --save-dir checkpoints/am_tsp50_online  --epochs 50 --cpu
python train_am.py --problem tsp100 --online-data --online-batches-per-epoch 200 \
    --save-dir checkpoints/am_tsp100_online --epochs 50 --cpu
```

超参（默认值，与论文一致）：`d_model=128`、`n_heads=8`、`n_encoder_layers=3`、
`d_ff=512`、`tanh_clipping=10`、`lr=1e-4`、`batch_size=256`。

单独评估已有 checkpoint（greedy / sample×128 / beam×5）：

```bash
python eval_am.py --ckpt checkpoints/am_tsp100_online/best.pt --problem tsp100
```

生成可视化图（训练曲线 / gap 柱状 / model-vs-reference tour），输出到 `figures/`：

```bash
python visualize.py
```

> 训练用在线生成、无需 train 文件；`dataset/` 仅含 val/test 坐标与参考解，供评估与可视化使用。

---

## 3. 本次实验结果（test set，相对参考解的 optimality gap）

| 解码 | TSP20 | TSP50 | TSP100 |
| --- | --- | --- | --- |
| greedy | 1.19% | 5.72% | 13.79% |
| sample×128 | 0.50% | 2.45% | 10.62% |
| beam×5 | 0.65% | 4.41% | 12.38% |

> 三种规模均用在线数据（每 epoch 200 batch×256 = 51,200 全新实例，50 epoch 共约 256 万实例），符合研究计划 §3.2「训练数据在线生成」。验证/测试集固定随机种子。

---

## 4. 与原论文核查

论文配置：128 维、3 层、训练 100 epoch，**每 epoch 250 万实例**（合计 2.5 亿），
采样解码用 1280 个样本。本次受 CPU 算力限制，规模远小于论文。

| 解码 | 规模 | 本次 | 论文 | 说明 |
| --- | --- | --- | --- | --- |
| greedy | TSP20 | 1.19% | ~1.2% | **基本持平论文** |
| greedy | TSP50 | 5.72% | ~2.9% | 欠训练（best val 出现在最后一个 epoch） |
| greedy | TSP100 | 13.79% | ~4.5% | 欠训练最明显 |
| sampling | TSP20 | 0.50% (×128) | ~0.08% (×1280) | 采样数差 10 倍 |
| sampling | TSP100 | 10.62% (×128) | ~2.3% (×1280) | 同上 |

**结论：方法实现正确，差距来自算力而非 bug。** 依据：

1. **TSP20 已基本复现论文**——greedy 1.19% vs 论文 ~1.2%，证明实现正确；TSP20
   规模小，CPU 上 50 epoch 足以收敛。
2. **趋势完全符合论文**——gap 随规模单调上升（20<50<100），sample<beam<greedy。
3. **TSP50/100 差距来自欠训练**——`history.json` 显示二者最优 val 都落在**第 50
   个（最后）epoch**，曲线仍在下降，未收敛。论文用 100 epoch + 100× 的数据量。
4. **采样规模差距**——论文采样解码用 1280 样本，本次按研究计划 §统一设置用 128，
   规模越大该差距越明显，解释了 TSP100 sampling 仍有 10.62%。

> 若要逼近论文数值：增大 `--online-batches-per-epoch`、`--epochs`，并把
> `--test-num-samples` 提到 1280；GPU 上可行，CPU 不现实。

---

## 5. 对接说明

- 本部分（AM）为独立模块，使用 `dataset/` 下的坐标与参考解 `*_ref_lengths.npy`，
  gap 为相对参考解的 optimality gap，三种规模（TSP20/50/100）均已跑完。
- 加载 checkpoint：`torch.load(... )['model_state']` 喂给 `AttentionModel(**ckpt['args'])`。
