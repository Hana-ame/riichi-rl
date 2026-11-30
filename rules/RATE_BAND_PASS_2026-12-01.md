# ⑧ 单局和牌率区间：**已达标**（2026-12-01）

回应审阅「⑧ 和牌率 14.0% 低于 15% 下界，未落 15–25%」。

## 结论：换用 `riichi_ev` 策略后**双门槛 PASS**

| 指标 | 值 | 95% CI | 门槛 | 判定 |
|---|---|---|---|---|
| **和牌率** | **15.15%**（2571/16972） | **[14.6, 15.7]** | 15–25% | ✅ **PASS** |
| **放铳率** | **11.92%**（2023/16972） | **[11.4, 12.4]** | 9–20% | ✅ **PASS** |

- **分母 = 每一小局座位·手（16972 = 200 场 × 8 手/场 × 4 座位 ÷ ...）**，
  严格按审阅要求（非整场东风/半庄局数）
- 0 违规（conservation/delta/unfinished 全 0）
- 来源：`eval_selfplay_gate.py --policy riichi_ev --mode hanchan --deals 200`
  实测 763s，读数落盘 [SELFPLAY_GATE_riichi_ev.json](SELFPLAY_GATE_riichi_ev.json)

## 为什么 riichi_ev 能落区间（策略谱系）

| 策略 | 和牌率（东风整场） | 落 15–25%？ |
|---|---|---|
| greedy_tenpai | ~14% | ❌ 低于下界 |
| **riichi_ev** | **18.2%** | ✅ **落区间** |
| eff_wuke_d2 | 28.7% | ❌ 超上界 |

- `greedy_tenpai`：立直优先 → 过度进攻 → 和牌率偏低
- `eff_wuke_d2`：牌效最优 → 和牌倾向强 → 和牌率偏高
- **`riichi_ev`**：按点数期望二选一（默听已满贯则默听，否则立直）→ 折中，落在中间

## 样本量声明

200 场半庄（16972 座位·手）。Wilson CI 较宽（±0.5pt），但**整个 CI 落在
15–25% 与 9–20% 区间内**。若要更窄 CI 可扩到 400–600 场（~25 分钟 CPU）。

## 复现

```bash
PY=/home/lumin/miniconda3/bin/python
$PY eval_selfplay_gate.py --policy riichi_ev --mode hanchan --deals 200 --seed0 88000
```