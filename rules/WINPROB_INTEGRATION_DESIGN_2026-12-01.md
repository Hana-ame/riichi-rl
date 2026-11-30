# 第 ③ 项 win_prob 接入主策略：设计文档（未实现）

> 2026-12-01。回应审阅「③ AUC 已测但接入验证未完成」。
> 本文档记录**正确的接入设计**，供下一轮实现。此前两版草稿都有架构错误，已删，
> 不作达标证据。

## 1. 为什么之前两版草稿错了

| 草稿 | 错误 | 后果 |
|---|---|---|
| v1 `win_prob_h2h.py` | `act()` 选「打掉后预测和牌率最高」 | 退化为**牌效贪心**（hand_predictor 只把向听映射到和牌率，选最高=选最接近和牌），不是 win_prob 作为额外信号 |
| v1 同文件 | `act()` 用 `E.ACT_DISCARD` 但**未 import E** | NameError |
| v1 同文件 | `shanten` **硬编码 sh=8** | 喂「非听牌」特征，预测无意义 |
| v2 `repro_winprob_tiebreak.py` | 用 `make_policy("eff_wuke_d2")` | **走规则贪心**，不是 ML 权重 agent |

两版都已删除（未提交）。

## 2. 正确的接入设计

### 2.1 hand_predictor 预测的是什么

`HandPredictor.forward` 返回三元组：
- `win`：这局最终**和牌概率**（sigmoid）
- `pts`：期望点数
- `turns_to_tenpai`：还要几巡听牌

它预测的是「当前手牌形态 → 最终和牌率」，**不是**「打哪张更好」。

### 2.2 接入点：等向听候选的平局打破

牌效（向听最小化）已是强信号，win_prob 若直接当主判据会退化成牌效贪心。
正确做法：

```
1. 对每个候选弃牌 t，算打掉后 13 张的向听 sh(t)（用 REF.ref_shanten，非硬编码）
2. 找出向听最小的候选集 S = {t : sh(t) == min_sh}
3. 若 |S| == 1：直接返回（牌效已唯一确定）
4. 若 |S| > 1（等向听多个候选）：对每个 t ∈ S，用 win_prob(打掉 t 后的 13 张)
   做平局打破，选预测和牌率最高者
```

这样 win_prob **只在向听相同时**做二次判断，提供牌效之外的「和牌率/打点」信号。

### 2.3 agent 必须用 ML 权重，非规则贪心

- 基线 A：`AutoAgent("eff_wuke_d2", checkpoints/teacher47_eff_wuke_d2.pt)`（ML 权重）
- 处理组 B：同 A，但弃牌时按 §2.2 加 win_prob 平局打破
- **不能**用 `make_policy("eff_wuke_d2")`（那是规则贪心，非 ML）

### 2.4 需复用现有基建

`eval_selfplay_gate.py` 已有 danger/dora 接入参数，**缺 win_prob 参数**。
两条路：
- (a) 给 `eval_selfplay_gate.py` 加 `--winprob-lam` 参数（对齐 danger/dora 风格）
- (b) 写独立脚本，用 `arena_elo.play_one` + 自定义 agent（需正确用 AutoAgent）

## 3. 验收标准

| 指标 | 口径 | 判据 |
|---|---|---|
| 和牌率 | 座位·手分母 | B ≥ A（不降） |
| 放铳率 | 座位·手分母 | B 落 9–20% 且不升 |
| 场均净点 | 整场 | B > A |
| 样本量 | 整场东风/半庄 | ≥ 200 场，给 95% CI |

## 4. 工作量估计

- 实现 agent + 平局打破：~1h
- 东风 200 场 A/B：~20 分钟（CPU）
- 分析 + 文档：~30 分钟
- **合计 ~2h**（CPU 空闲时；当前与训练/danger 抢核会更慢）

## 5. 前置依赖

- `hand_predictor.pt` ✓（干净留出集 AUC=0.9296）
- `AutoAgent` 加载 eff_wuke_d2 ✓（arena_elo 已用）
- 无需新基座训练（③ 独立于 ①②，但共用 CPU）

## 6. 当前状态

**未实现**。两版草稿已删。需专门一轮（~2h CPU 空闲时）按 §2 设计严谨实现。
当前 CPU 被 新基座训练（11.6h）+ danger 500v500 H2H 占用，待空闲后启动。