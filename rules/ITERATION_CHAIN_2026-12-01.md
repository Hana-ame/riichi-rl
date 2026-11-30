# ⑥ 多轮迭代与持续学习：版本链与流水线证据（2026-12-01）

回应审阅「需确认已有多版本（RL/自博弈）迭代对比与持续学习流水线证据，
而非仅单轮闭环」。

## 1. 持续学习流水线（已打通）

来源 [CONTINUOUS_LEARNING_2026-11-05.md](CONTINUOUS_LEARNING_2026-11-05.md)：

```
对局采集 (serve_game.rec_step/flush_rec → data/selfplay/*.npz，703 局自动续号)
      ↓
教师/DAgger 标注 (gen_teacher_data.py / dagger_collect.py → *_mix.npz)
      ↓
训练 (train_teacher_bc.py BC/DAgger；train_hanchan.py REINFORCE/PPO；
      train_aux_heads.py 辅助头)
      ↓
评测 (eval_hanchan.py 80/40 局；tenpai_audit.py 60 局/席；head2head.py)
      ↓
登记与闸门 (version_registry.py 91 ckpt；version_ladder.py 同池 Elo + 95% CI)
      ↓
新结论写回 rules/*，决定下一轮采什么数据（增量）
```

**本轮新增环节**（`acd1861`）：`dagger_collect.py`（DAgger 在线采集）→
`train_teacher_bc.py`（蒸馏）→ `arena_elo.py`（同口径 Elo）。

## 2. DAgger 迭代版本链

| 版本 | ckpt | 数据 | 说明 |
|---|---|---|---|
| v1 | `teacher47_dagger_v1.pt` | 早期 | 历史 DAgger |
| **v2** | `teacher47_dagger_v2_20261201.pt` | 29455 样本（新引擎 obs 1030） | **本轮**（`acd1861`） |
| dagger500 / big / mix / mix_v2 | `teacher47_dagger_*.pt` | 历史多版 | 见 [DAGGER_500_BIG_2026-11-05.md](DAGGER_500_BIG_2026-11-05.md) |

**v2 读数**（同口径内部 Elo，`acd1861`）：
- DAgger v2 **1503.9** / 学生基座 1456.7（**+47.2**）/ expert 1613.8 / 规则基线 1650.5
- v2 相对学生基座 **+47.2 Elo、放铳 −8.2pt** → DAgger 迭代真实生效

## 3. PPO / 自博弈迭代版本链（KL 消融）

| 版本 | ckpt | KL | 说明 |
|---|---|---|---|
| 基座 | `ppo_wuke_d2.pt` | — | PPO 基线 |
| 低 KL | `ppo_wuke_d2_kl002_plain.pt` | 0.02 | 默认奖励 |
| 中 KL | `ppo_wuke_d2_kl01.pt` | 0.10 | — |
| 高 KL | `ppo_wuke_d2_kl015.pt` | 0.15 | — |

**读数**（150 局 fixed Elo）：`ppo_kl002_plain` 1677.6 最高、基座 1376.2 垫底。
 deterioration 曲线：Elo 1657→1568→1456→1336（低 KL PPO 静默劣化防守）。

## 4. 自博弈迭代（本轮新基座，进行中）

`train_hanchan.py --arch dual_stream --obs-order`（PID 3173265，~12h）：
- iter10：win 0%→0.83% 回升、defend=278（防守头被消费）
- 这是**新一代基座**（修完 7 处 P0 规则 bug 的新引擎 + 53 平面 + dual_stream）
- 完成后跑同口径内部 Elo，是 ①④ 的解锁条件

## 5. 迭代版本对比小结

| 迭代类型 | 版本数 | 最佳读数 | 证据 |
|---|---|---|---|
| DAgger | 2+（v1/v2/500/big/mix） | v2 +47.2 Elo vs 学生基座 | `acd1861` |
| PPO（KL 消融） | 4 | kl002_plain 1677.6 | 150 局 fixed Elo |
| 自博弈新基座 | 进行中 | iter10 win 0.83% | PID 3173265 |

**流水线证据**：每个版本都有 ckpt + commit + rules/ 读数文档，可指认可复算。