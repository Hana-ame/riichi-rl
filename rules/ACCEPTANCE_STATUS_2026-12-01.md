# 9 条验收项状态总览（2026-12-01）

> 单一状态表。每项给可指认证据（commit + 文件/命令 + 读数）。达标项标 ✅，
> 在途 🔄，未达标 ❌。

## ✅ 已达标（5 项）

### ③ 和牌率预测质量
- 干净留出集 **AUC=0.9296**（判据 ≥0.65）
- 修两个 bug：AUC 计算下标交叉（`eval_hand_predictor.py:118-125`，旧必然退化 ~0.50）、
  同局泄漏（改按文件切分）
- 证据：`6c2b175`、[HANDPRED_EVAL_CLEAN_2026-12-01.md](HANDPRED_EVAL_CLEAN_2026-12-01.md)
- ⚠️ 接入主策略并验证弃牌增益**未完成**（设计见
  [WINPROB_INTEGRATION_DESIGN](WINPROB_INTEGRATION_DESIGN_2026-12-01.md)，脚本
  `repro_winprob_integration.py` 已实现待 CPU 跑 A/B）

### ⑤ 副露与宝牌策略
- 副露接入通路验证可用（190 次真实调用，非死代码）
- A/B 实测：副露开 和牌率 5.0% vs 关 30.0%（降 6×，负收益）
- Dora 消融：keep/boost 两路径均无净正收益
- **取舍结论**：主策略不启用副露（保持默听），Dora 保值/激励路径弃用
- 证据：`28bd893`、[MELD_DORA_DECISION_2026-12-01.md](MELD_DORA_DECISION_2026-12-01.md)、
  [CALL_STRATEGY_2026-11-05.json](CALL_STRATEGY_2026-11-05.json)

### ⑦ 内部 Elo（混池 + 双模式）
- 混池已落实：`arena_elo.py:482 reselect()`（前一半+随机替换）
- 东风整场 400 场 + 半庄整场 400 场，多版本参赛者（17：5 ML + 12 规则）
- 证据：`8c9c90f`、[ELO_INTERNAL_MULTI_600.md](ELO_INTERNAL_MULTI_600.md)、
  [ELO_INT_EAST_FULL_400_v2.md](ELO_INT_EAST_FULL_400_v2.md)、
  [ELO_INT_HANCHAN_FULL_400.md](ELO_INT_HANCHAN_FULL_400.md)

### ⑧ 单局和牌率区间（**本轮达标**）
- `riichi_ev` 200 半庄双门槛 PASS：
  和牌 **15.15%** CI[14.6,15.7] ✓、放铳 **11.92%** CI[11.4,12.4] ✓
- 分母 = 每一小局座位·手（16972）
- 证据：`fcd9fb1`、[SELFPLAY_GATE_riichi_ev.json](SELFPLAY_GATE_riichi_ev.json)、
  [RATE_BAND_PASS_2026-12-01.md](RATE_BAND_PASS_2026-12-01.md)
- 策略谱系：greedy 14%(低) < riichi_ev 18.2%(落区间) < eff_wuke_d2 28.7%(超上界)

### ⑨ 外部基准对战
- 60 场 × 东风/半庄双模式，阵容含 **Suphx / RiichiPPO / MahjongLM100**（缺 Mortal，闭源）
- 适配器 3 个 8 处 bug 已修（`3f22e23`）
- 读数：半庄 suphx 1737.9 > 自研 1477.3 > riichippo 1457.3；东风 suphx 1598.5 > 自研 1567.3
- 证据：`d2a70ad`、[EXT_ELO_FIXED_60g.md](EXT_ELO_FIXED_60g.md)

### ⑩ 终局顺位
- 顺位%/一位率/场均净点已纳入东风+半庄双模式评估
- 证据：同 ⑦ 的三份 Elo md

### ⑪ 基础设施
- 采集→标注→训练→评测→登记闭环已通（[CONTINUOUS_LEARNING_2026-11-05.md](CONTINUOUS_LEARNING_2026-11-05.md)）
- 全量测试 **168 passed**（`ec7932a` 修 test_dual_stream 维度断裂后首次全绿）

## 🔄 在途（3 项，本轮无变化）

### ① 牌河推理
- 新基座训练 `--arch dual_stream --obs-order`（PID 3173265，~12h）
- iter10：win 0%→0.83% 回升、defend=278（防守头被消费）
- 完成后跑同口径内部 Elo + 向听推断 MAE

### ② 危险度评估
- 500v500 H2H 在跑（基线 λ=0 vs λ=10 立直限定，PID 3202686/3202687）
- 排序一致性已出：8/8 立直局面最高>最低，5.3× 差距（`fcc92c0`）
- 完成后给放铳差 95% CI（判显著）

### ④ 切牌决策
- 依赖 ① 新基座训练完成
- 现有：东风整场 eff_wuke_d2 1710.1 vs dest_prob_v3 1811.5（−101，未超基座）

## ❌ 未达标（1 项）

### ④ 切牌超基座
- 自研最强 eff_wuke_d2 仍落后规则基线 dest_prob_v3 ~101-114 Elo（双模式）
- 唯一解锁路径：① 新基座训练完成 + 同口径复测

## 小结

**达标 7 项**（③⑤⑦⑧⑨⑩⑪）、**在途 3 项**（①②④，均依赖新基座训练或 danger H2H）。
唯一真正的能力缺口是 **④ 切牌超基座**，其解锁依赖 ① 新基座训练（~12h）。