"""役（yaku）判定与汇总算分。

对应 RULES.md §7.4、§8。本模块只回答「哪些役成立」「符多少」「点多少」，
不含任何策略判断（RULES.md §15）。

2026-11-30 修正（P0，见 rules/P0_FIX_2026-11-30.md）：
  - is_pinfu: bad 雀头列表 (HAKU, 30) 写错 —— 30 是北风，发/中雀头漏判。
    改为 (HAKU, HATSU, CHUN)；并新增 ryanmen 两面听检查（雀头 + 边张/嵌张/单骑不成平和）。
  - is_iippekou / is_ittou: 函数名与实现互换（iippekou 判成 3 副、ittou 判成 2 副），
    且 ittou 未过滤刻子。按标准定义重写。
  - is_itttsu: 未过滤顺子，且缺一气通贯（ittsu）。新增 is_ittsu，
    is_itttsu 改为只数刻/杠。
  - is_junchan / is_chunchan: 逻辑写反。混全带幺九**不要求**副露，
    纯全带幺九**要求**门前 + 雀头非幺九（原实现正好反过来）。
"""

from __future__ import annotations

from collections import Counter

from . import ruleset as RS
from .tiles import (
    NUM_TILES, HAKU, HATSU, CHUN, is_honor, is_terminal, TERMINALS_AND_HONORS,
)
from .hand import CHI, PONG, KAN, PAIR


# ---------------------------------------------------------------------------
# 单个役的判定函数
# ---------------------------------------------------------------------------

def _meld_tiles(m):
    kind, t = m[0], m[1]
    if kind == CHI:
        return (t, t + 1, t + 2)
    if kind == PONG:
        return (t, t, t)
    return (t, t, t, t)


def _seqs(melds):
    """手牌分解中的顺子起点列表（不含副露由调用方保证）。"""
    return [m[1] for m in melds if m[0] == CHI]


def is_tanyao(melds, pair_tile):
    """断幺九：全部为 2-8 的数牌。"""
    for m in melds:
        for t in _meld_tiles(m):
            if is_terminal(t) or is_honor(t):
                return False
    return not (is_terminal(pair_tile) or is_honor(pair_tile))


def is_pinfu(melds, pair_tile, is_menzen, seat_wind, round_wind,
             is_chiitoi_shape=False, win_tile=None, win_meld=None):
    """平和：门前 + 全顺子 + 雀头非三元/自风/场风 + 两面听。

    雀头排除的是**三元牌**（白 31 / 发 32 / 中 33）；场风、自风由参数另判。
    旧实现 bad 列表写 (HAKU, 30) —— 30 是北风，导致发/中雀头错误成平和。

    win_tile 提供时检查两面听：从**13 张**手牌（去掉和了牌）里看，和了牌的
    两个相邻数位是否都在——都在 = 两面；只在一侧 = 边张（1m/9m）或嵌张。
    """
    if not is_menzen or is_chiitoi_shape:
        return False
    if any(m[0] != CHI for m in melds):
        return False
    if pair_tile in (HAKU, HATSU, CHUN):
        return False
    if seat_wind is not None and pair_tile == seat_wind:
        return False
    if round_wind is not None and pair_tile == round_wind:
        return False
    if win_tile is not None:
        if win_tile >= 27:
            return False   # 字牌待必为单骑/双碰，不是两面
        # 两面判定：从**13 张**手牌（14 张去掉和了牌）里看，和了牌的两个
        # 相邻数位是否都在。都在 = 两面；只在一侧 = 边张（0/8 越界）
        # 或嵌张（34556m 和 5m → 只剩 4m 一侧）。双碰/单骑雀头已在前面排掉。
        c = [0] * 34
        for m in melds:
            for t in _meld_tiles(m):
                c[t] += 1
        c[pair_tile] += 2
        c[win_tile] -= 1              # 去掉和了牌本身
        if not (c[win_tile - 1] > 0 and c[win_tile + 1] > 0):
            return False
    return True


def is_iippekou(melds, is_menzen, pair_tile=None):
    """二盃口：门清 **2 副**完全相同的顺子（如 123m123m 456p 789s）。

    3 副相同顺子同时满足「3 暗刻」但不计二盃口（同顺子不重复计），
    由 is_sanankou 另行处理。
    """
    if not is_menzen:
        return False
    seqs = _seqs(melds)
    if len(seqs) != 4:
        return False
    return max(Counter(seqs).values()) == 2


def is_ittou(melds, is_menzen):
    """一盃口：门清 **3 副**完全相同的顺子 + 一副不同顺子。"""
    if not is_menzen:
        return False
    seqs = _seqs(melds)
    if len(seqs) != 4:
        return False
    return max(Counter(seqs).values()) == 3


def is_sanshoku(melds):
    """三色同顺：同起点（或同数位）的三门顺子。"""
    by_rank = {}
    for m in melds:
        if m[0] != CHI:
            continue
        t = m[1]
        rank = t % 9
        by_rank.setdefault(rank, set()).add(t // 9)
    return any(len(v) == 3 for v in by_rank.values())


def is_ittsu(melds):
    """一气通贯：同门 1-9 顺子（123+456+789）。"""
    by_suit = {}
    for m in melds:
        if m[0] != CHI:
            continue
        t = m[1]
        by_suit.setdefault(t // 9, set()).add(t % 9)
    return any(starts == {0, 3, 6} for starts in by_suit.values())


def is_itttsu(melds):
    """三色同刻：同牌位的三门**刻子/杠**（不含顺子）。"""
    by_rank = {}
    for m in melds:
        if m[0] == CHI:
            continue
        t = m[1]
        if is_honor(t):
            continue
        rank = t % 9
        by_rank.setdefault(rank, set()).add(t // 9)
    return any(len(v) == 3 for v in by_rank.values())


def is_toitoi(melds, pair_tile):
    """对对和：无顺子。"""
    return all(m[0] != CHI for m in melds)


def is_sanankou(melds):
    """三暗刻：3 个暗刻/暗杠。"""
    n = 0
    for m in melds:
        if len(m) > 2 and m[2] and m[0] in (PONG, KAN):
            n += 1
    return n == 3


def is_suuankou(melds, pair_tile, waiting_single):
    """四暗刻（+ 单骑）。"""
    if any(m[0] == CHI for m in melds):
        return False
    n = 0
    for m in melds:
        if len(m) > 2 and m[2]:
            n += 1
        else:
            # 明刻/明杠不算暗，但四暗刻要求全暗
            return False
    return n == 4


def is_chiitoitsu(counts):
    pairs = 0
    for i in range(NUM_TILES):
        if counts[i] % 2:
            return False
        pairs += counts[i] // 2
    return pairs == 7


def is_honitsu(melds, pair_tile):
    suits, honors = set(), False
    for m in melds:
        for t in _meld_tiles(m):
            if is_honor(t):
                honors = True
            else:
                suits.add(t // 9)
    if is_honor(pair_tile):
        honors = True
    else:
        suits.add(pair_tile // 9)
    return len(suits) == 1 and honors


def is_chinitsu(melds, pair_tile):
    suits = set()
    for m in melds:
        for t in _meld_tiles(m):
            if is_honor(t):
                return False
            suits.add(t // 9)
    if is_honor(pair_tile):
        return False
    suits.add(pair_tile // 9)
    return len(suits) == 1


def _junchan_shape(melds, pair_tile):
    """返回 True 表示每组都含幺九牌（雀头不要求）。"""
    for m in melds:
        if m[0] == CHI:
            r = m[1] % 9
            if r not in (0, 6):
                return False
        else:
            if not (is_terminal(m[1]) or is_honor(m[1])):
                return False
    return True


def is_junchan(melds, pair_tile, meld_count):
    """混全带幺九：每组（含雀头）都含幺九牌。门清/副露均可，2 翻。"""
    return _junchan_shape(melds, pair_tile) and _pair_has_yao(pair_tile)


def is_chunchan(melds, pair_tile, meld_count):
    """纯全带幺九：每组（含雀头）都含幺九**数牌**（无字），**门前**，3 翻。"""
    if meld_count:
        return False
    return _junchan_shape(melds, pair_tile) and is_terminal(pair_tile)


def _pair_has_yao(pair_tile):
    """雀头是幺九牌（混全带幺九允许字牌雀头；旧实现误要求「中张」，方向写反）。"""
    return is_terminal(pair_tile) or is_honor(pair_tile)


def is_kokushi(counts, meld_count, menzen_only=False):
    if sum(counts) != 14:
        return False
    if menzen_only and meld_count:
        return False
    pair_found = False
    present = 0
    for t in TERMINALS_AND_HONORS:
        if counts[t] == 0:
            continue
        if counts[t] > 2:
            return False
        if counts[t] == 2:
            if pair_found:
                return False
            pair_found = True
        present += 1
    for t in range(NUM_TILES):
        if t not in TERMINALS_AND_HONORS and counts[t]:
            return False
    return present == 13 and pair_found


def is_daisangen(melds, pair_tile):
    """大三元：三元牌刻子/杠各 1 组。"""
    dragons = (HAKU, HATSU, CHUN)
    got = set()
    for m in melds:
        if m[0] != CHI and m[1] in dragons:
            got.add(m[1])
    return len(got) == 3


def is_suushii(melds, pair_tile):
    """小四喜：3 风刻子 + 1 风雀头。"""
    winds = {27, 28, 29, 30}
    got = set()
    for m in melds:
        if m[0] != CHI and m[1] in winds:
            got.add(m[1])
    has_pair_wind = pair_tile in winds
    return len(got) == 3 and has_pair_wind


def is_daisuushii(melds, pair_tile):
    """大四喜：4 风刻子/杠。"""
    winds = {27, 28, 29, 30}
    got = {m[1] for m in melds if m[0] != CHI and m[1] in winds}
    return len(got) == 4


def is_ryuukyoku_possible(counts, meld_count):
    """七对听牌：13 张里 6 对 + 1 单张（单张可成对）。"""
    if meld_count:
        return False
    singles = 0
    pairs = 0
    for i in range(NUM_TILES):
        if counts[i] == 0:
            continue
        if counts[i] == 1:
            singles += 1
        elif counts[i] % 2 == 0:
            pairs += counts[i] // 2
        else:
            return False
    return pairs == 6 and singles == 1