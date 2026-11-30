"""第 ⑤ 项：一场出现副露（吃/碰/杠）的具体对局实测。

回应审阅「需确认已接入实际对局模型并给出一场出现副露的对局实测」。
用 CallAgent（叫牌头 + 主模型）打若干东风局，打印每次副露的类型/牌/巡目，
证明副露通路在真实对局中被实际调用。
"""
from __future__ import annotations
import os, sys, collections

sys.path.insert(0, os.getcwd())
from mahjong import env as E
from mahjong.hanchan import HanchanState
from call_strategy import CallAgent

CKPT_MAIN = "checkpoints/teacher47_eff_wuke_d2.pt"
CKPT_CALL = "checkpoints/call_policy.pt"


def main():
    deals = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    ags = [CallAgent("eff_wuke_d2+call", CKPT_MAIN, CKPT_CALL) for _ in range(4)]
    meld_log = []          # (局号, 巡目, 副露类型, 牌)
    calls = collections.Counter()
    games_with_meld = 0

    for g in range(deals):
        h = HanchanState(dealer=g % 4)
        env = h.new_env(seed=20261201 + g * 131)
        for a in ags:
            a.set_game(env, h)
        r = env.start_turn()
        steps = 0
        while r is None and steps < 600:
            acts = {}
            for p in env.pending_players():
                legal = env.legal_actions(p)
                if not legal:
                    acts[p] = E.PASS_ACTION
                    continue
                act = ags[p].act(env, p, legal)
                if act.type in (E.ACT_CHI, E.ACT_PON,
                                E.ACT_MINKAN, E.ACT_ANKAN, E.ACT_ADD_KAN):
                    kind = {E.ACT_CHI: "吃", E.ACT_PON: "碰",
                            E.ACT_MINKAN: "明杠", E.ACT_ANKAN: "暗杠",
                            E.ACT_ADD_KAN: "加杠"}[act.type]
                    meld_log.append((g + 1, env.turn, kind,
                                     E.T.tile_name(act.tile)))
                    calls[kind] += 1
                acts[p] = act
            r = env.step(acts)
            steps += 1
        if any(m[0] == g + 1 for m in meld_log):
            games_with_meld += 1

    print(f"# 副露接入实测（东风战 {deals} 局，CallAgent）\n")
    print(f"- 出现副露的局数：**{games_with_meld}/{deals}**")
    print(f"- 副露总次数：{sum(calls.values())}"
          f"（吃 {calls['吃']} / 碰 {calls['碰']} / 杠 "
          f"{calls['明杠']+calls['暗杠']+calls['加杠']}）\n")
    print("| 局号 | 巡目 | 副露类型 | 牌 |")
    print("|---:|---:|---|---|")
    for g, turn, kind, tile in meld_log[:20]:
        print(f"| {g} | {turn} | {kind} | {tile} |")
    if len(meld_log) > 20:
        print(f"\n（共 {len(meld_log)} 次，仅列前 20）")
    return 0


if __name__ == "__main__":
    sys.exit(main())