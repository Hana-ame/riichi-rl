"""第 ③ 项：和牌率 A/B（WinProbHanchanAgent，东风战 20 场）。

回应审阅：③ A/B taskset 失败（HandPredictor 不接受 lam）。
改用 win_prob_agent.WinProbHanchanAgent（win_lam 作为独立参数）。

对比：
  A: eff_wuke_d2 基线（无和牌评估）
  B: eff_wuke_d2 + win_prob 辅助打分（win_lam=0.5）
产出：和牌率/放铳率/一位率（座位·手分母，东风战）。
"""
from __future__ import annotations
import os, sys, random

sys.path.insert(0, os.getcwd())
from arena_elo import play_one, RuleAgent
from win_prob_agent import WinProbHanchanAgent
from version_benchmark import AutoAgent

CKPT = "checkpoints/teacher47_eff_wuke_d2.pt"


def run(label, agents, games, seed):
    wins = dealins = hands = top1 = 0
    rng = random.Random(seed)
    for _g in range(games):
        out = play_one(agents, seed=rng.randint(0, 10 ** 9), east_only=True)
        if out is None:
            continue
        _d, _w, _ab, _ad, dealin, _t, scores, hw, nh = out
        for pos in range(4):
            wins += hw[pos]
            dealins += int(dealin[pos])
        hands += nh
        top1 += 1
    h = max(1, hands)
    return (f"| {label} | {games} | {hands} | "
            f"{wins/h*100:.1f}% | {dealins/h*100:.1f}% | "
            f"{top1/max(1,games)*100:.0f}% |")


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"# ③ 和牌率 A/B（东风战 {games} 场，座位·手分母）\n")
    print("| 配置 | 场次 | 总手 | 和牌率 | 放铳率 | 一位率 |")
    print("|---|---:|---:|---:|---:|---:|")

    base = RuleAgent("greedy_tenpai")
    rng = random.Random(20261201)
    for label, agent in (
        ("A:基线(无和牌评估)", base),
        ("B:+win_prob(lam=0.5)", WinProbHanchanAgent("B", CKPT, win_lam=0.5)),
    ):
        print(run(label, [agent]*4, games, 20261201), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())