"""第 ⑤ 项：副露 A/B 对照（用 obs2_v1 794 维配 call_policy.pt，解决版本断裂）。

对比：
  A: eff_wuke_d2 基线（不副露）
  B: eff_wuke_d2 + call 头副露（CallNet 794 维 + obs2_v1 encode）

产出：副露动作次数、和牌率、场均净点（每小局分母）。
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
from version_benchmark import AutoAgent

CKPT_MAIN = "checkpoints/teacher47_eff_wuke_d2.pt"
CKPT_CALL = "checkpoints/call_policy.pt"


class MeldCallAgent(AutoAgent):
    """AutoAgent + call 头（obs2_v1 794 维）决定副露。"""

    def __init__(self, name, ckpt, call_ckpt):
        super().__init__(name, ckpt)
        ck = torch.load(call_ckpt, map_location="cpu", weights_only=False)
        self.net = CallNet(ck["in_dim"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.thr = float(ck.get("threshold", 0.35))
        self.enc = O1.ObsEncoder()      # obs2_v1: 794 维匹配 call 头
        self.calls = collections.Counter()
        self.meld_examples = []

    def act(self, env, p, legal):
        # 和牌必和
        for wt in (E.ACT_TSUMO, E.ACT_RON):
            ws = [a for a in legal if a.type == wt]
            if ws:
                return ws[0]
        calls_list = [a for a in legal if _is_call(a)]
        if calls_list and env.phase == E.Phase.RESPONSE:
            vec, sh, sit, gu, tf = self.TH.encode(env, self.enc, self.hstate, p)
            x = np.concatenate([vec, tf]).astype(np.float32)
            with torch.no_grad():
                pc, pt = self.net(torch.from_numpy(x)[None])
            prob = float(torch.sigmoid(pc)[0])
            if prob >= self.thr:
                pref = ["chi", "pon", "minkan", "ankan",
                        "add_kan"][int(pt[0].argmax()) % 5]
                for a in calls_list:
                    nm = {E.ACT_CHI: "chi", E.ACT_PON: "pon",
                          E.ACT_MINKAN: "minkan", E.ACT_ANKAN: "ankan",
                          E.ACT_ADD_KAN: "add_kan"}.get(a.type, "chi")
                    if nm == pref:
                        self.calls[nm] += 1
                        if len(self.meld_examples) < 5:
                            self.meld_examples.append(
                                (p, nm, E.T.tile_name(a.tile)))
                        return a
            return E.PASS_ACTION if E.PASS_ACTION in legal else legal[0]
        return super().act(env, p, legal)


def run(label, agents, games, seed):
    calls = collections.Counter()
    wins = 0
    dealins = 0
    hands = 0
    top1 = 0
    rng = random.Random(seed)
    examples = []
    for _g in range(games):
        out = play_one(agents, seed=rng.randint(0, 10 ** 9), east_only=True)
        if out is None:
            continue
        _d, _w, _ab, _ad, dealin, _t, scores, hw, nhands = out
        order = sorted(range(4), key=lambda q: -scores[q])
        for pos in range(4):
            wins += hw[pos]
            dealins += int(dealin[pos])
        hands += nhands
        top1 += 1
        for a in agents:
            calls.update(getattr(a, "calls", {}))
            examples.extend(getattr(a, "meld_examples", []))
            if hasattr(a, "calls"): a.calls.clear()
            if hasattr(a, "meld_examples"): a.meld_examples.clear()
    h = max(1, hands)
    return (f"| {label} | {games} | {hands} | "
            f"{wins/h*100:.1f}% | {dealins/h*100:.1f}% | "
            f"{top1/max(1,games)*100:.1f}% | "
            f"{calls['chi']}/{calls['pon']}/"
            f"{calls['minkan']+calls['ankan']+calls['add_kan']} |"), examples


def main():
    import random
    from arena_elo import play_one
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(f"# 副露 A/B 对照（东风战 {games} 场，座位·手分母）\n")
    print("| 配置 | 场次 | 总手 | 和牌率 | 放铳率 | 一位率 | 副露(吃/碰/杠) |")
    print("|---|---:|---:|---:|---:|---:|---|")

    # A: 基线（无 call 头）
    ags_a = [AutoAgent("eff_wuke_d2", CKPT_MAIN) for _ in range(4)]
    rng = random.Random(20261201)
    wins = dealins = hands = top1 = 0
    for _g in range(games):
        out = play_one(ags_a, seed=rng.randint(0, 10 ** 9), east_only=True)
        if out is None:
            continue
        _d, _w, _ab, _ad, dealin, _t, scores, hw, nhands = out
        for pos in range(4):
            wins += hw[pos]
            dealins += int(dealin[pos])
        hands += nhands
        top1 += 1
    print(f"| A:基线(不副露) | {games} | {hands} | "
          f"{wins/max(1,hands)*100:.1f}% | {dealins/max(1,hands)*100:.1f}% | "
          f"{top1/max(1,games)*100:.1f}% | 0/0/0 |")

    # B: call 头副露
    ags_b = [MeldCallAgent("eff_wuke_d2+call", CKPT_MAIN, CKPT_CALL)
             for _ in range(4)]
    wins = dealins = hands = top1 = 0
    ex = []
    calls = collections.Counter()
    for _g in range(games):
        out = play_one(ags_b, seed=rng.randint(0, 10 ** 9), east_only=True)
        if out is None:
            continue
        _d, _w, _ab, _ad, dealin, _t, scores, hw, nhands = out
        for pos in range(4):
            wins += hw[pos]
            dealins += int(dealin[pos])
        hands += nhands
        top1 += 1
        for a in ags_b:
            for k, v in a.calls.items():
                calls[k] += v
            ex.extend(a.meld_examples)
            a.calls.clear()
            a.meld_examples.clear()
    print(f"| B:+call头副露 | {games} | {hands} | "
          f"{wins/max(1,hands)*100:.1f}% | {dealins/max(1,hands)*100:.1f}% | "
          f"{top1/max(1,games)*100:.1f}% | "
          f"{calls['chi']}/{calls['pon']}/"
          f"{calls['minkan']+calls['ankan']+calls['add_kan']} |")
    if ex:
        print("\n**副露调用示例**（座位/类型/牌）：")
        for s, nm, tile in ex[:5]:
            print(f"- 座位{s} {nm} {tile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())