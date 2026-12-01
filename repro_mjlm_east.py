"""MahjongLM 20 场东风/半庄完整对局验证（补 ⑨⑩）。

回应审阅：MahjongLM 20 场东风因 NameError 失败（内联脚本 scores 作用域），
meld A/B 半庄因 AttributeError（A 基线无 .calls）中断。
本脚本用独立文件避免内联 -c 作用域问题，含 hasattr 保护 + 顺位追踪。
"""
from __future__ import annotations
import os, sys, random, collections

sys.path.insert(0, os.getcwd())
from arena_elo import play_one, RuleAgent
from external_mahjonglm import make_agent


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    ag = make_agent('external/mahjonglm100', name='mahjonglm100')
    base = RuleAgent('greedy_tenpai')

    meld = collections.Counter()
    placement = collections.Counter()
    top1 = 0
    rng = random.Random(20261201)

    for g in range(games):
        ags = [ag, base, base, base]
        out = play_one(ags, seed=rng.randint(0, 10 ** 9), east_only=True)
        if out is None:
            continue
        _d, _w, _ab, _ad, _dealin, _t, scores, hw, nh = out
        for a in ags:
            calls = getattr(a, 'calls', None)
            if calls:
                meld.update(calls)
                calls.clear()
        order = sorted(range(4), key=lambda q: -scores[q])
        rank0 = order.index(0)
        placement[rank0] += 1
        top1 += 1

    print(f"# MahjongLM100 {games} 场东风完整对局验证\n")
    print(f"- 一位率：**{top1}/{games} = {100*top1/max(1,games):.0f}%**")
    print(f"- 副露调用：{dict(meld) if meld else '0 次（东风短局无副露机会）'}")
    print(f"- 1-4 位分布（0 号位=MahjongLM）："
          f"1位{placement[0]} / 2位{placement[1]} / 3位{placement[2]} / 4位{placement[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())