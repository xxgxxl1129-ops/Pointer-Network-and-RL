# Pointer-Network-and-RL
深度学习课程作业，求解组合优化问题及扩展探索

本选题关注深度学习在组合优化问题中的应用与扩展。首先复现经典方法，如 Pointer Network，并结合强化学习（如策略梯度、PPO 等）求解典型问题（如 TSP）。在此基础上，进行探索性扩展，复现 Attention Model（Kool et al.），并尝试多智能体强化学习（MARL）以提升大规模问题求解效率；最后探索利用生成模型如 GAN）生成候选解。重点在于奖励函数设计、训练稳定性以及模型在不同规模或问题类型上的泛化能力。

参考论文链接汇总

| 方法 | 论文 | 链接 |
| --- | --- | --- |
| Pointer Network | Pointer Networks | https://arxiv.org/abs/1506.03134 |
| Pointer + RL | Neural Combinatorial Optimization with Reinforcement Learning | https://arxiv.org/abs/1611.09940 |
| 策略梯度 | Policy Gradient Methods for Reinforcement Learning with Function Approximation | https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html |
| PPO | Proximal Policy Optimization Algorithms | https://arxiv.org/abs/1707.06347 |
| Attention Model | Attention, Learn to Solve Routing Problems! | https://arxiv.org/abs/1803.08475 |
| Attention Model OpenReview | Attention, Learn to Solve Routing Problems! | https://openreview.net/forum?id=ByxBFsRqYm |
| MARL | Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments | https://arxiv.org/abs/1706.02275 |
| Multi-agent routing | Solving Multi-Agent Routing Problems using Deep Attention Mechanisms | https://doi.org/10.1109/TITS.2020.3009289 |
| Multi-vehicle routing MARL | Multi-Vehicle Routing Problems with Soft Time Windows: A Multi-Agent Reinforcement Learning Approach | https://arxiv.org/abs/2002.05513 |
| GAN | Generative Adversarial Nets | https://papers.nips.cc/paper/5423-generative-adversarial-nets |
| Conditional GAN | Conditional Generative Adversarial Nets | https://arxiv.org/abs/1411.1784 |

