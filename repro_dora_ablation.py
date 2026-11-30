"""第 5 项实测：Dora（宝牌/赤宝牌）价值权衡的消融读数。

对比三个 agent 在同一东风对战口径下的 和牌率/放铳率/顺位：
  A. lam=0, keep=False  —— 不打宝牌权重（基线）
  B. lam=1.0, keep=False —— 宝牌激励立直/自摸（boost 路径）
  C. lam=1.0, keep=True  —— 宝牌保值（打宝牌扣分，keep 路径）
"""
from __future__ import annotations
import os, sys, random
import collections

sys.path.insert(0, os.getcwd())
from arena_elo import play_one
from dora_agent import DoraValueAgent

CKPT = "checkpoints/teacher47_eff_wuke_d2.pt"


def build_agents():
    return [
        DoraValueAgent("A:lam0(基线)", CKPT, lam=0.0, keep=False),
        DoraValueAgent("B:boost(立直激励)", CKPT, lam=1.0, keep=False),
        DoraValueAgent("C:keep(宝牌保值)", CKPT, lam=1.0, keep=True),
        DoraValueAgent("D:keep(lam=3强保值)", CKPT, lam=3.0, keep=True),
    ]


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    agents = build_agents()
    n = len(agents)
    stats = {i: {"hands": 0, "wins": 0, "dealins": 0, "top1": 0,
                 "games_played": 0}
             for i in range(n)}
    calls = [collections.Counter() for _ in range(n)]
    rng = random.Random(20261201)

    for g in range(games):
        seats = rng.sample(range(n), 4)
        table = [agents[i] for i in seats]
        out = play_one(table, seed=rng.randint(0, 10**9), east_only=True)
        if out is None:
            continue
        delta, winner, _ab, _ad, dealin, tenhou, scores, hw, nhands = out
        order = sorted(range(4), key=lambda p: -scores[p])   # order[0]=第一名座位
        played_this = set()
        for pos, i in enumerate(seats):
            stats[i]["hands"] += nhands
            stats[i]["wins"] += hw[pos]
            stats[i]["dealins"] += int(dealin[pos])
            stats[i]["games_played"] += 1
            if order[0] == pos:                     # 该座位拿第一
                stats[i]["top1"] += 1
        for pos, i in enumerate(seats):
            for k, v in table[pos].__dict__.get("calls", {}).items():
                calls[i][k] += v

    print(f"# Dora 价值权衡消融（东风战 {games} 场，座位·手分母）\n")
    print("| 配置 | 上场场次 | 总手 | 和牌率 | 放铳率 | 一位率 | 副露(吃/碰/杠) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for i in range(n):
        s = stats[i]
        h = max(1, s["hands"])
        nm = agents[i].name
        games_i = s["top1"] and games or games   # top1 已按场计
        c = calls[i]
        # 一位率 = 拿第一的场数 / 该配置上场场数（用 top1 与其出场场次比）
        # 出场场次需单独统计
        print(f"| {nm} | {s['games_played']} | {s['hands']} | "
              f"{s['wins']/h*100:.1f}% | {s['dealins']/h*100:.1f}% | "
              f"{s['top1']/max(1,s['games_played'])*100:.1f}% | "
              f"{c['chi']}/{c['pon']}/{c['kan']} |")
    print("\n> 座位·手分母；一位率 = 该配置拿第一的场数/其上场场数。")
    return 0


if __name__ == "__main__":
    sys.exit(main())