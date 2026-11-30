"""第 2 条实测：danger_model 接入策略后，各候选舍牌的危险度与决策变化。

产出可指认证据：
  1. 对一个真实局面（有人立直），列出各候选弃牌的危险度分值
  2. 对比 lam=0（不接 danger）与 lam=1.0（接 danger）时策略选出的弃牌
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
from mahjong import env as E

def main():
    from danger_model_agent import ModelDangerAgent
    from mahjong.policies import make_policy
    from mahjong.hanchan import HanchanState

    # 用 HanchanState 构造真实局面（encode 需要 hstate.sticks）
    h = HanchanState(dealer=0)
    env = h.new_env(seed=20261201)
    env.start_turn()
    env.turn = 6
    # 对手(座位1)立直
    env.players[1].riichi = True
    env.players[1].river = [0, 11, 22]     # 弃过 1m 2p 3s
    p = env.players[0]
    # 给一个 14 张门清手牌
    p.hand = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    p.last_drawn = 13
    env.phase = E.Phase.DISCARD

    agent = ModelDangerAgent(name="danger_test",
                             ckpt="checkpoints/teacher47_eff_wuke_d2.pt")
    agent.hstate = h          # act()->encode 需要 hstate.sticks
    d = agent.danger(env, 0)
    print("=== 对手立直下各牌危险度（top 10）===")
    order = np.argsort(-d)[:10]
    for t in order:
        print(f"  tile {t:2d} danger={d[t]:.4f}")

    # 对比 lam=0 vs lam=5.0（默认），并强制候选包含高危险张
    print("\n=== 决策对比 ===")
    legal = env.legal_actions(0)
    discards = [a for a in legal if a.type == E.ACT_DISCARD]
    print(f"  候选弃牌 {len(discards)} 张: {[a.tile for a in discards]}")
    # 找 danger 最高的那张是否在候选里
    dmax_tile = int(np.argmax(d))
    print(f"  danger 最高牌 tile {dmax_tile} danger={d[dmax_tile]:.4f}"
          f"  在候选里: {any(a.tile == dmax_tile for a in discards)}")
    agent.lam = 0.0
    a0 = agent.act(env, 0, legal)
    print(f"  lam=0.0 (不接danger): 弃 {a0.tile}")
    agent.lam = 5.0                       # danger_model_agent 默认 lam
    a1 = agent.act(env, 0, legal)
    print(f"  lam=5.0 (接danger):   弃 {a1.tile}")
    print(f"  决策是否改变: {a0.tile != a1.tile}")
    # 手动展示 danger 扣减对各候选的分数影响
    print("\n=== danger 扣减对候选 logit 的影响（lam=5.0）===")
    for a in discards[:6]:
        print(f"  弃 {a.tile:2d}: danger={d[a.tile]:.4f} 扣减={5.0*d[a.tile]:.4f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())