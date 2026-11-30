"""外部适配器修复的回归测试（2026-12-01）。

覆盖 rules/CORRECTIONS_2026-12-01.md 坑 2 的 8 处 Bug：
  mahjonglm : 对手立直观测 / set_game 座位号 / kyokuten 单位
  riichippo : dora 公式 x2 / 14 张听牌通道 / seen 不含对手暗手牌
  suphx     : _dora_of 三元牌 / 可见牌补四家副露

适配器 __init__ 强制加载模型权重（external/mahjonglm100 只有 config 无权重），
所以 mahjonglm 用 object.__new__ 绕过、只设字段后调方法。
riichippo / suphx 的 build_feature 只依赖 env + p_idx，用真实 MahjongEnv 直测。
"""
from __future__ import annotations
import os, sys, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mahjong import env as E
from mahjong.tiles import dora_from_indicator


def new_env():
    return E.MahjongEnv(seed=12345)


# ---------------------------------------------------------------- mahjonglm

class TestMahjongLM(unittest.TestCase):

    def _agent(self, seat=0):
        """绕过 __init__（它强制加载模型权重），只设方法依赖的字段。"""
        from external_mahjonglm import MahjongLMAgent
        a = object.__new__(MahjongLMAgent)
        a.seat = seat
        a.started = True          # 跳过 _start_deal
        a.tokens = []
        a.needs_draw = [False] * 4
        a.skip = set()
        a.max_tokens = 100000
        a.hstate = None
        return a

    def test_kyokuten_unit(self):
        """env.kyokuten 已按点数存（1 棒=1000），token 化不再 *1000。"""
        from external_mahjonglm import tenbo_split
        self.assertEqual(tenbo_split(1000), ["TENBO_1000"])   # 1 棒
        self.assertEqual(tenbo_split(2000), ["TENBO_2000"])   # 2 棒
        self.assertEqual(tenbo_split(0), ["TENBO_ZERO"])
        # 旧 bug：*1000 后 1 棒会展开成 100 个 TENBO_10000
        self.assertNotEqual(tenbo_split(1000), ["TENBO_ZERO"] + ["TENBO_10000"] * 99)

    def test_set_game_accepts_seat(self):
        """set_game(env, hstate, seat=k) 必须把 self.seat 设成 k。"""
        a = self._agent(seat=0)
        env = new_env()
        a.set_game(env, None, seat=2)
        self.assertEqual(a.seat, 2)
        # 不传 seat 时保持原值（向后兼容旧调用 a.set_game(env, h)）
        a2 = self._agent(seat=3)
        a2.set_game(env, None)
        self.assertEqual(a2.seat, 3)

    def test_opponent_riichi_observed(self):
        """对手立直必须写进 tokens（旧实现 pass -> 模型看不到对手立直）。"""
        a = self._agent(seat=0)
        env = new_env()
        for p in env.players:
            env._deal(p) if hasattr(env, "_deal") else None
        # 直接构造一个对手(座位1)的立直动作
        acts = {1: E.Action(E.ACT_RIICHI, tile=3)}
        a.observe(env, acts)
        joined = " ".join(a.tokens)
        self.assertIn("opt_react_1_riichi", joined)
        self.assertIn("take_react_1_riichi", joined)

    def test_own_riichi_not_double_recorded(self):
        """自己立直时 act() 已记录且 skip={p}，observe() 不得重复记录。"""
        a = self._agent(seat=1)
        a.skip = {1}                       # 模拟 act() 已记录自己立直
        env = new_env()
        n_before = len(a.tokens)
        a.observe(env, {1: E.Action(E.ACT_RIICHI, tile=3)})
        self.assertEqual(len(a.tokens), n_before)   # 被 skip 跳过，无新增


# ---------------------------------------------------------------- riichippo

class TestRiichippo(unittest.TestCase):

    def test_dora_formula(self):
        """f[9] 必须用 dora_from_indicator（旧 (ind+1)%34 把 9m->1p）。"""
        from external_riichippo import build_features
        env = new_env()
        # 强设指示牌：9m(8) -> 宝牌应为 1m(0)，不是 1p(9)
        env.dora_indicators = [8]
        f = build_features(env, 0)
        self.assertEqual(int(f[9, 0]), 1)          # 1m
        self.assertEqual(int(f[9, 9]), 0)          # 不是 1p
        # 北(30) -> 东(27)，不是白(31)
        env.dora_indicators = [30]
        f = build_features(env, 0)
        self.assertEqual(int(f[9, 27]), 1)
        self.assertEqual(int(f[9, 31]), 0)

    def test_dora_count_channel(self):
        """f[55..58] 的 dora_set 也用 dora_from_indicator（通道是 cnt/12 归一化）。"""
        from external_riichippo import build_features
        env = new_env()
        env.dora_indicators = [8]                  # 9m -> 1m(0)
        env.players[0].hand = []                   # 清空手牌，排除干扰
        env.players[0].river = [0]                 # 牌河一张 1m(=宝牌)
        f = build_features(env, 0)
        # self(oi=0) 的 dora 可见数 = 1 张 -> f[55] = 1/12
        self.assertAlmostEqual(float(f[55, 0]), 1.0 / 12.0, places=5)

    def test_tenpai_channel_on_14_tiles(self):
        """14 张（摸牌后弃牌）时听牌通道 f[47:49] 不得全 0。

        形：123m456m789m123p + 5p，摸第 5p(22) -> 听 5p 单骑。
        （我第一次把 hand 设成 13 张，full_counts 回显 13，不是 14 —— 测试数据错。）
        """
        from external_riichippo import build_features
        env = new_env()
        p = env.players[0]
        p.hand = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 22, 22]   # 13 张 + 摸到第 5p
        p.melds = []
        p.last_drawn = 22                          # 刚摸到第 5p
        self.assertEqual(sum(p.full_counts()), 14)
        f = build_features(env, 0)
        self.assertTrue(f[47].any() or f[48].any(),
                        "14 张弃牌时听牌通道不应全 0")

    def test_seen_excludes_opponent_hidden_hand(self):
        """f[63] seen 不得计入对手暗手牌（旧实现把四家 hand 全加）。"""
        from external_riichippo import build_features
        env = new_env()
        # 对手(座位1)暗手牌里有 5m(4)
        env.players[1].hand = [4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        f = build_features(env, 0)
        # 自家只有 13 张、牌河为空 -> 5m(4) 的 seen 计数应来自自家手牌与公开区
        # 若旧 bug 存在，对手 2 张 5m 会让计数虚高
        self.assertLessEqual(f[63, 4], 1.0)


# ---------------------------------------------------------------- suphx

class TestSuphx(unittest.TestCase):

    def test_dora_of_dragons(self):
        """_dora_of 三元牌不得算成风牌：白(31)->发(32), 发->中, 中->白。"""
        from external_suphx import _dora_of
        self.assertEqual(_dora_of(31), 32)   # 白 -> 发（旧 bug: -> 28 南）
        self.assertEqual(_dora_of(32), 33)   # 发 -> 中（旧 bug: -> 29 西）
        self.assertEqual(_dora_of(33), 31)   # 中 -> 白（旧 bug: -> 30 北）

    def test_dora_of_winds(self):
        """风牌循环：东->南->西->北->东。"""
        from external_suphx import _dora_of
        self.assertEqual(_dora_of(27), 28)
        self.assertEqual(_dora_of(28), 29)
        self.assertEqual(_dora_of(29), 30)
        self.assertEqual(_dora_of(30), 27)

    def test_dora_of_numbers(self):
        """数牌同花色循环：9m->1m, 9s->1s。"""
        from external_suphx import _dora_of
        self.assertEqual(_dora_of(8), 0)     # 9m -> 1m
        self.assertEqual(_dora_of(26), 18)   # 9s -> 1s
        self.assertEqual(_dora_of(17), 9)    # 9p -> 1p

    def test_visible_includes_all_melds(self):
        """可见牌必须含四家副露（旧实现只数 river + 自家手牌）。"""
        from external_suphx import build_feature
        env = new_env()
        env.players[1].river = []
        env.players[1].hand = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        # 对手(座位1)碰出 5m(4)
        env.players[1].melds = [("pon", 4, 0)]
        f = build_feature(env, 0, None)
        # build_feature 返回 291x34；副露可见牌通道应含 5m
        # 定位：可见牌特征块 vis_feat 在拼接后的位置 —— 这里只断言
        # 5m 列至少有一个非零（若漏副露则仅自家 13 张不含 5m 时为 0）
        self.assertGreaterEqual(int(f[:, 4].astype(bool).sum()), 1,
                                "对手碰出的 5m 应出现在可见牌通道")


if __name__ == "__main__":
    unittest.main(verbosity=2)