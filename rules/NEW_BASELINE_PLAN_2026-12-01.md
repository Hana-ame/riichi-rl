# 新基座训练方案（合并第 1 条牌河顺序 + 第 2 条危险张防守头）

> 2026-12-01。审阅要求：① 牌河推理与 ② 危险张不要拆成两次大训练，合并进
> 同一轮新基座（修完规则的新引擎 + obs2(order=True) + dual_net 事件流/防守头）。
> 前置已就绪：`--obs-order` 开关（`f5ce941`）、`DualStreamMahjongNet` danger 头、
> 整场口径 arena（`d559ce1`/`b12097f`/`aed1159`）。

## 1. 架构（已验证可跑）

- **入口**：`train_hanchan.py --arch dual_stream --obs-order`
- **网络**：`DualStreamMahjongNet`（含 `aux_danger_head` 防守头 + 事件流 Transformer）
- **观测**：obs2 `order=True` → **53 平面**（默认 29 + 24 顺序平面），obs 长度 **1834**
- **保留**：riichi / turn / wall_left 等**合法场况特征**（去泄漏只针对
  `opp_shanten.py` 离线评测，绝不动主策略特征，见 `rules/CORRECTIONS_2026-12-01.md` 坑 1）
- **数据**：自对弈**在线生成**（不需预生成 npz），每 iter 并行跑 `--hanchans` 个半庄

smoke 已验证：`--arch dual_stream --obs-order --hanchans 4 --iters 1` exit=0，
ckpt 保存 `obs_order=True, in_planes=53`，单 iter **73s**。

## 2. 训练量与耗时

| 配置 | 值 | 耗时（CPU 单机） |
|---|---|---|
| hanchans/iter | 8 | — |
| iters | 400 | 单 iter ~146s（8 手）→ **~16h** |
| iters（精简） | 150 | 实测 **278s/iter → ~11.6h**（dual_stream+53 平面比估算慢一倍） |
| PPO epochs | 2 | — |
| KL | 0.0（先看纯策略） | — |

**已启动**（2026-12-01 03:45）：150 iter 精简版，PID 3173265，日志
`/tmp/train_dual_order.log`，产物 `checkpoints/dual_order_base_v1.pt`。
iter0 读数：win=0.00%（初版随机策略，需观察后续 iter 是否回升）。

## 3. 验收标准

| 指标 | 口径 | 门槛 |
|---|---|---|
| 内部 Elo | 整场口径 `arena_elo.py --mode hanchan --games 400` | **> dest_prob_v3 1650**（第 4 项超基座） |
| 对手向听推断 MAE | `opp_shanten_leak.py` 去泄漏评测 | 增益 **≥ 0.178 MAE**（已证实的 order 真实增益下限） |
| 放铳率 | 整场座位·手分母 | 落 **9–20%** 且不升 |
| 和牌率 | 整场座位·手分母 | 落 **15–25%** |
| 防守头 | danger 头是否被策略消费 | 接入后放铳相对基线**不升** |

## 4. 启动命令

```bash
PY=/home/lumin/miniconda3/bin/python
OMP_NUM_THREADS=4 setsid nohup $PY train_hanchan.py \
    --arch dual_stream --obs-order \
    --hanchans 8 --iters 150 --ppo-epochs 2 \
    --save-every 25 --out checkpoints/dual_order_base_v1.pt \
    > /tmp/train_dual_order.log 2>&1 < /dev/null &
```

## 5. 与旧权重的关键差异

- 旧 150 局基线（ppo_kl002 等）全部是**旧错误规则引擎 + 22 平面**训的，
  只能当摸底基线。
- 本轮新基座：**修完 7 处 P0 规则 bug 的新引擎** + **53 平面（含牌河顺序）**+
  **dual_stream 事件流/防守头**，是真正的新一代基座。
- DAgger v2（`acd1861`）是手口径旧管线产物，需在新基座下重做蒸馏。

## 6. 风险与回退

- 若 150 iter 后内部 Elo 仍未超 dest_prob_v3：先排查 order 平面是否真被
  策略消费（对照 `order=False` 同 iters 的 ablation）。
- 若训练发散（win_rate 崩到 0）：参考既有结论——低 KL PPO 会静默劣化防守
  （放铳 8.3%→14.7%），需检查 KL/clip 设置。
- 数据增量与清洗：DAgger 蒸馏时新对局需与旧 npz 合并并去重（同局决策点）。