"""第 ③ 项：hand_predictor win_prob 接入主策略（等向听候选平局打破）。

按 rules/WINPROB_INTEGRATION_DESIGN_2026-12-01.md §2 实现：
  1. 每个候选弃牌 t 算打掉后 13 张向听 sh(t)（REF.ref_shanten，非硬编码）
  2. 找向听最小候选集 S = {t : sh(t) == min_sh}
  3. |S|==1 -> 直接返回（牌效已唯一确定）
  4. |S|>1 -> win_prob 平局打破（选预测和牌率最高者）

agent 用 AutoAgent（ML 权重 teacher47_eff_wuke_d2），非规则贪心。
对比：A = AutoAgent 基线；B = AutoAgent + win_prob 平局打破。
"""
from __future__ import annotations
import os, sys, random
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from arena_elo import play_one
from version_benchmark import AutoAgent
from mahjong import env as E
from mahjong import refengine as REF


class WinProbTiebreakAgent(AutoAgent):
    """AutoAgent + 等向听候选的 win_prob 平局打破。"""

    def __init__(self, name, ckpt, hp_ckpt=None):
        super().__init__(name, ckpt)
        from hand_predictor import HandPredictor
        path = hp_ckpt or os.path.join(ROOT, "checkpoints", "hand_predictor.pt")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.hp = HandPredictor(ck["in_dim"])
        self.hp.load_state_dict(ck["state_dict"])
        self.hp.eval()

    def _win_prob(self, counts, pl):
        sh = REF.ref_shanten(tuple(int(x) for x in counts))
        from hand_predictor import build_feature
        feat = build_feature(
            hand_counts=counts, melds=len(pl.melds), riichi=pl.riichi,
            shanten=sh, left=len(self._wall) - self._wall_idx,
            dora=self._dora)
        x = torch.from_numpy(feat).unsqueeze(0)
        with torch.no_grad():
            out = self.hp(x)
        return float(out[0][0])

    def act(self, env, p, legal):
        discards = [a for a in legal if a.type == E.ACT_DISCARD]
        if not discards:
            return super().act(env, p, legal)
        pl = env.players[p]
        # 1) 按打掉后向听数分组
        groups = {}
        for a in discards:
            c = np.zeros(34, dtype=np.int8)
            for t in pl.hand:
                if t != a.tile:
                    c[t] += 1
            sh = REF.ref_shanten(tuple(int(x) for x in c))
            groups.setdefault(sh, []).append((a, c))
        min_sh = min(groups)
        cands = groups[min_sh]
        if len(cands) == 1:
            return cands[0][0]
        # 2) 等向听 -> win_prob 平局打破
        self._wall = env.wall
        self._wall_idx = env.wall_idx
        self._dora = env.dora_indicator if env.dora_indicator is not None else -1
        best, best_wp = None, -1.0
        for a, c in cands:
            wp = self._win_prob(c, pl)
            if wp > best_wp:
                best_wp, best = wp, a
        return best


ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(ROOT, "checkpoints", "teacher47_eff_wuke_d2.pt")


def run(agent_cls, agent_name, games, seed):
    wins = [0] * 4
    dealins = [0] * 4
    hands_total = 0
    top1 = 0
    rng = random.Random(seed)
    ags = [agent_cls(agent_name, CKPT) for _ in range(4)]
    for _g in range(games):
        out = play_one(ags, seed=rng.randint(0, 10 ** 9), east_only=True)
        if out is None:
            continue
        _delta, _winner, _ab, _ad, dealin, _tenhou, scores, hw, nhands = out
        order = sorted(range(4), key=lambda q: -scores[q])
        for pos in range(4):
            wins[pos] += hw[pos]
            dealins[pos] += int(dealin[pos])
        hands_total += nhands
        top1 += 1
    tw, td = sum(wins), sum(dealins)
    return {
        "games": games, "hands": hands_total,
        "win_rate": round(100.0 * tw / max(1, hands_total), 1),
        "deal_in_rate": round(100.0 * td / max(1, hands_total), 1),
        "top1_rate": round(100.0 * top1 / max(1, games), 1),
    }


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    print(f"# 第③项 win_prob 平局打破接入验证（东风战 {games} 场，座位·手分母）\n")
    print("| 配置 | 场次 | 总手 | 和牌率 | 放铳率 | 一位率 |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, cls, nm in (
            ("A:基线 AutoAgent", AutoAgent, "eff_wuke_d2"),
            ("B:+win_prob平局打破", WinProbTiebreakAgent, "eff_wuke_d2+wp")):
        r = run(cls, nm, games, 20261201)
        print(f"| {label} | {r['games']} | {r['hands']} | "
              f"{r['win_rate']}% | {r['deal_in_rate']}% | {r['top1_rate']}% |")
    print("\n> 座位·手分母；小样本，仅证接入管线可跑。")
    return 0


if __name__ == "__main__":
    sys.exit(main())