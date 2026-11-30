"""win_prob 辅助打分 H2H 验证（commit ② 闭环）。

对比：
  A: eff_wuke_d2（基线）
  B: eff_wuke_d2 + win_prob 辅助打分（λ=0.5）

判据：B 的和牌率/场均点数是否显著优于 A。
"""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from arena_elo import HanchanAgent
from hand_predictor import HandPredictor, build_feature
from mahjong import env as E
from mahjong import refengine as REF


class WinProbHanchanAgent(HanchanAgent):
    """在 HanchanAgent 基础上，加 win_prob 辅助打分。

    ⚠️ 未完成/未验证的实验草稿（本文件从未提交、从未跑通 H2H）。
    已知问题：
      - act() 用「打掉后预测和牌率最高」选牌 = 牌效贪心（hand_predictor 只把
        向听映射到和牌率，选最高=选最接近和牌），不是 win_prob 作为额外信号
        的合理外挂。
      - 与 hand_predictor 干净留出集 AUC=0.9296 的评估口径不一致（那是决策点
        级预测质量，非弃牌决策增益）。
    结论：③ 和牌率预测「干净留出集 AUC 已实测」✓，但「接入主策略并验证弃牌
    增益」仍未完成。本文件保留作占位，接入需重做。
    """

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

    def act(self, env, p, legal):
        # 未验证的草稿逻辑，勿用于达标证据（见类 docstring）。
        discards = [a for a in legal if a.type == E.ACT_DISCARD]
        if not discards or self.hp is None:
            return super().act(env, p, legal)
        scored = []
        for a in discards:
            wp = self._win_prob_after(env, p, a.tile)
            scored.append((wp, a))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    def _win_prob_after(self, env, p, tile):
        pl = env.players[p]
        counts = np.zeros(34, dtype=np.int8)
        for t in pl.hand:
            if t != tile:
                counts[t] += 1
        sh = REF.ref_shanten(tuple(counts))
        feat = build_feature(
            hand_counts=counts,
            melds=len(pl.melds),
            riichi=pl.riichi,
            shanten=sh,
            left=len(env.wall) - env.wall_idx,
            dora=env.dora_indicator if env.dora_indicator is not None else -1,
        )
        x = torch.from_numpy(feat).unsqueeze(0)
        with torch.no_grad():
            out = self.hp(x)
        return float(out[0][0])


if __name__ == "__main__":
    print("模块加载测试通过")
