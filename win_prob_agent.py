import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from arena_elo import HanchanAgent
from hand_predictor import HandPredictor, build_feature


class WinProbHanchanAgent(HanchanAgent):
    """在 HanchanAgent 基础上，加 win_prob 辅助打分。"""

    def __init__(self, name, ckpt, win_lam=0.5, hp_ckpt=None):
        super().__init__(name, ckpt)
        self.win_lam = float(win_lam)
        hp_path = hp_ckpt or os.path.join(ROOT, "checkpoints", "hand_predictor.pt")
        if os.path.exists(hp_path):
            ck = torch.load(hp_path, map_location="cpu", weights_only=False)
            self.hp = HandPredictor(ck["in_dim"])
            self.hp.load_state_dict(ck["state_dict"])
            self.hp.eval()
        else:
            self.hp = None

    def _win_prob(self, env, p):
        from mahjong import refengine as REF
        pl = env.players[p]
        counts = np.zeros(34, dtype=np.int8)
        for t in pl.hand:
            counts[t] += 1
        # 简化：用向听数作为特征
        from mahjong import refengine as REF
        sh = REF.ref_shanten(tuple(counts))
        feat = build_feature(
            hand_counts=counts,
            melds=len(pl.melds),
            riichi=pl.riichi,
            shanten=sh,
            left=len(env.wall) - env.wall_idx,
            dora=env.dora_indicator or -1,
        )
        x = torch.from_numpy(feat).unsqueeze(0)
        with torch.no_grad():
            out = self.hp(x)
        if isinstance(out, tuple):
            return float(out[0][0])
        return float(out[0])


if __name__ == "__main__":
    print("模块加载测试通过")
