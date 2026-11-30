"""第 ⑤ 项：用 obs2_v1(794 维) 配 call_policy.pt，在当前引擎采副露动作分布。

解决版本断裂：call_policy.pt in_dim=794 = obs2_v1(774) + touch8 + sit12。
用 obs2_v1 encode 替代当前 obs2(1018)，即可在当前引擎加载 call 头产副露。
"""
from __future__ import annotations
import os, sys, collections
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from mahjong import env as E
from mahjong.hanchan import HanchanState
from mahjong import obs2_v1 as O1
from call_strategy import CallNet, _is_call

CKPT_MAIN = "checkpoints/teacher47_eff_wuke_d2.pt"
CKPT_CALL = "checkpoints/call_policy.pt"


def main():
    from mahjong.policies import make_policy
    deals = int(sys.argv[1]) if len(sys.argv) > 1 else 12

    # call 头（obs2_v1 794 维）
    ck = torch.load(CKPT_CALL, map_location="cpu", weights_only=False)
    net = CallNet(ck["in_dim"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    thr = float(ck.get("threshold", 0.35))
    enc = O1.ObsEncoder()          # obs2_v1: 22 平面 -> 794 维匹配 call 头

    # 主模型（当前引擎，ML 权重）
    from version_benchmark import AutoAgent
    main_ag = AutoAgent("eff_wuke_d2", CKPT_MAIN)

    meld_log = []
    calls = collections.Counter()
    games_with_meld = 0
    from train_hanchan import encode

    for g in range(deals):
        h = HanchanState(dealer=g % 4)
        env = h.new_env(seed=20261201 + g * 131)
        main_ag.set_game(env, h)
        # 每家都用 call 头决定副露，主模型弃牌
        r = env.start_turn()
        steps = 0
        while r is None and steps < 600:
            acts = {}
            for p in env.pending_players():
                legal = env.legal_actions(p)
                if not legal:
                    acts[p] = E.PASS_ACTION
                    continue
                calls_list = [a for a in legal if _is_call(a)]
                if calls_list and env.phase == E.Phase.RESPONSE:
                    # 用 call 头（obs2_v1 794 维）判
                    vec, sh, sit, gu, tf = encode(env, enc, h, p)
                    x = np.concatenate([vec, tf]).astype(np.float32)
                    with torch.no_grad():
                        pc, pt = net(torch.from_numpy(x)[None])
                    prob = float(torch.sigmoid(pc)[0])
                    if prob >= thr:
                        pref = ["chi", "pon", "minkan", "ankan",
                                "add_kan"][int(pt[0].argmax()) % 5]
                        picked = None
                        for a in calls_list:
                            nm = {E.ACT_CHI: "chi", E.ACT_PON: "pon",
                                  E.ACT_MINKAN: "minkan",
                                  E.ACT_ANKAN: "ankan",
                                  E.ACT_ADD_KAN: "add_kan"}.get(a.type, "chi")
                            if nm == pref:
                                picked = (a, nm)
                                break
                        if picked:
                            a, nm = picked
                            meld_log.append((g + 1, env.turn, nm,
                                             E.T.tile_name(a.tile)))
                            calls[nm] += 1
                            acts[p] = a
                            continue
                    acts[p] = E.PASS_ACTION if E.PASS_ACTION in legal else legal[0]
                    continue
                acts[p] = main_ag.act(env, p, legal) if legal else E.PASS_ACTION
            r = env.step(acts)
            steps += 1
        if any(m[0] == g + 1 for m in meld_log):
            games_with_meld += 1

    print(f"# 副露接入实测（obs2_v1 794 维 + call_policy，东风战 {deals} 局）\n")
    print(f"- 出现副露的局数：**{games_with_meld}/{deals}**")
    print(f"- 副露总次数：{sum(calls.values())}"
          f"（吃 {calls['chi']} / 碰 {calls['pon']} / 明杠 {calls['minkan']}"
          f" / 暗杠 {calls['ankan']} / 加杠 {calls['add_kan']}）\n")
    print("| 局号 | 巡目 | 副露类型 | 牌 |")
    print("|---:|---:|---|---|")
    for g, turn, nm, tile in meld_log[:20]:
        print(f"| {g} | {turn} | {nm} | {tile} |")
    if len(meld_log) > 20:
        print(f"\n（共 {len(meld_log)} 次，仅列前 20）")
    return 0


if __name__ == "__main__":
    sys.exit(main())