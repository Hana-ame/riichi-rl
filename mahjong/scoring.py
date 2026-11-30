"""算分汇总：把一副和了分解变成 (yaku 列表, han, fu, 点数)。

对应 RULES.md §7（符/番）、§8（结算表）、§9（和了流程）。

本模块只回答「哪些役成立、符多少、值多少点」。
它不回答「这手牌好不好」「该打哪张」—— 那是策略网络的事（RULES.md §15）。

数据流
------
    decomposition (melds + pair) + 场面标志
      -> 役满判定（短路）
      -> 普通役判定 -> 番数汇总
      -> 符（跳符 + 符翻）
      -> 查表得点
"""

from __future__ import annotations

from . import ruleset as RS
from . import yaku as Y
from . import hand as H
from .tiles import NUM_TILES, is_honor, is_terminal
from .hand import CHI, PONG, KAN

MENZEN_FU = 20
MELD_FU = 10
KAN_FU = 8
HAKU, HATSU, CHUN = 31, 32, 33


class ScoreResult:
    """一副牌的完整算分结果。

    points = 和了方总共收的点数（不含跳满以上；跳满以上见 limit_points）
    """

    __slots__ = ("yakus", "han", "fu", "points", "yakuman_mult",
                 "is_menzen", "is_valid")

    def __init__(self, yakus, han, fu, points, yakuman_mult, is_menzen):
        self.yakus = tuple(yakus)
        self.han = han
        self.fu = fu
        self.points = points
        self.yakuman_mult = yakuman_mult
        self.is_menzen = is_menzen
        self.is_valid = bool(yakus) or yakuman_mult > 0

    def __repr__(self):
        return (f"Score[{'+'.join(self.yakus) or 'no-yaku'} "
                f"han={self.han} fu={self.fu} "
                f"yakuman={self.yakuman_mult} pts={self.points}]")


# ---------------------------------------------------------------------------
# 符
# ---------------------------------------------------------------------------

def _pon_kan_fu(tile, is_kan, is_open):
    """刻子/杠的符。对照 MahjongRepository/mahjong 的 _PON_KAN_FU_TABLE。

    中张:  暗刻 4 / 明刻 2 / 暗杠 16 / 明杠 8
    幺九:  暗刻 8 / 明刻 4 / 暗杠 32 / 明杠 16
    """
    terminal = is_honor(tile) or is_terminal(tile)
    if is_kan:
        return (16 if is_open else 32) if terminal else (8 if is_open else 16)
    return (4 if is_open else 8) if terminal else (2 if is_open else 4)


def compute_fu(melds, pair_tile, is_menzen, seat_wind, round_wind,
               is_pinfu=False, is_tsumo=False, win_tile=None,
               win_meld=None, chiitoi=False):
    """计算符。

    对照实现（2026-10-04 外部核验，源：MahjongRepository/mahjong 2.0.0
    FuCalculator.calculate_fu）：

    1. 刻子/杠符按表（暗/明 × 中张/幺九 × 刻/杠）
    2. 雀头符：场风/自风/白 各 2（可叠加）
    3. 边张 2 / 嵌张 2 / 单骑 2（只对门前）
    4. 自摸额外 2 符（符已为 0 时不给）
    5. 底符：门前放铳 30；副露或自摸 20
    6. 末尾统一向上取整到 10
    """
    if chiitoi:
        return 25

    is_open_hand = not is_menzen
    fu = 0

    for m in melds:
        kind, t = m[0], m[1]
        concealed = len(m) > 2 and m[2]
        if kind == PONG:
            fu += _pon_kan_fu(t, False, not concealed)
        elif kind in (KAN, "ankan", "minkan", "addkan"):
            fu += _pon_kan_fu(t, True, not concealed)

    valued = 0
    if pair_tile in (HAKU, HATSU, CHUN):
        valued += 1
    if seat_wind is not None and pair_tile == seat_wind:
        valued += 1
    if round_wind is not None and pair_tile == round_wind:
        valued += 1
    fu += 2 * valued

    if is_menzen and win_meld is not None and win_tile is not None:
        if win_meld[0] == H.PAIR:
            if win_tile == win_meld[1]:
                fu += 2
        elif win_meld[0] == H.CHI:
            start = win_meld[1]
            rank = start % 9
            if win_tile == start + 2 and rank == 0:
                fu += 2
            elif win_tile == start and rank == 6:
                fu += 2
            elif win_tile == start + 1:
                fu += 2

    if is_tsumo and fu > 0:
        fu += 2

    # 副露 0 符（如副露断幺平和形）补 2 符 -> 22 进位至 30 符，必须在加底符前判定
    if is_open_hand and fu == 0:
        fu += 2

    base = 30 if (is_menzen and not is_tsumo) else 20
    fu += base

    # --- 向上取整到 10 ---
    # 注意：门前平和**不需要**再翻到 40。外部核验（2026-10-04，
    # MahjongRepository/mahjong 2.0.0 FuCalculator）显示门前平和放铳
    # 就是 30 符——底符本身已是 30。原实现误加一次「符翻」顶到 40。
    fu = (fu + 9) // 10 * 10
    return fu

# ---------------------------------------------------------------------------
# 役的番数表
# ---------------------------------------------------------------------------

YAKU_HAN = {
    "断幺九": 1,
    "立直": 1,
    "一发": 1,
    "门前清": 1,
    "一盃口": 1,
    "平和": 1,
    "一飜": 1,
    "役牌:白": 1,
    "役牌:发": 1,
    "役牌:中": 1,
    "役牌:场风": 1,
    "役牌:自风": 1,
    "对对和": 2,
    "三暗刻": 2,
    "三色同顺": 2,
    "一气通贯": 2,
    "三色同刻": 2,
    "混全带幺九": 2,
    "纯全带幺九": 3,
    "二盃口": 3,
    "七对子": 2,
    "混老头": 2,
    "三暗刻单骑": 2,
    "双立直": 2,
    "清一色": 6,
    "混一色": 3,
    "字一色": 13,
}

#: 副露时 -N 番的役（喰下，RULES.md §7.4）。门清原值见 YAKU_HAN。
#: 对照 refengine 实测（2026-11-30）：
#:   纯全带幺九 门清 Chantai han=3 → 副露 Chantai han=2，减 1
#:   混一色 门清 3 → 副露 2，减 1
#:   一气通贯 门清 Ittsu han=2 → 副露 Ittsu han=1，减 1
#:   三色同顺/三色同刻/混全带幺九 门清 2 → 副露 1，减 1
#: 清一色、二盃口本就要求门清，不在此表。
YAKU_HAN_OPEN_REDUCED = {
    "混全带幺九": 1,
    "纯全带幺九": 1,
    "混一色": 1,
    "三色同顺": 1,
    "一气通贯": 1,
    "三色同刻": 1,
}

YAKUMAN_1 = 4     # 役满
YAKUMAN_2 = 6     # 双倍役满
YAKUMAN_HAN = {4: 13, 6: 26}   # 记番时用的近似值


# ---------------------------------------------------------------------------
# 役满判定
# ---------------------------------------------------------------------------

def _count_kan(melds):
    return sum(1 for m in melds if m[0] == KAN)


def yakuman_multiplier(melds, pair_tile, counts, meld_count):
    """返回役满倍数（0 = 非役满）。"""
    mult = 0

    if Y.is_kokushi(counts, meld_count):
        mult = max(mult, YAKUMAN_1)

    if len(melds) == 4 and all(m[0] != CHI for m in melds) and \
            all(len(m) > 2 and m[2] for m in melds):
        mult = max(mult, YAKUMAN_1)   # 四暗刻（含单骑）

    if Y.is_daisuushii(melds, pair_tile):
        mult = max(mult, YAKUMAN_2)

    if Y.is_suushii(melds, pair_tile):
        mult = max(mult, YAKUMAN_1)

    if Y.is_daisangen(melds, pair_tile):
        mult = max(mult, YAKUMAN_1)

    if all(is_honor(t) for t in _all_tiles(melds, pair_tile)):
        mult = max(mult, YAKUMAN_1)   # 字一色

    if _count_kan(melds) == 4:
        mult = max(mult, YAKUMAN_1)   # 四杠

    return mult


def _all_tiles(melds, pair_tile):
    out = []
    for m in melds:
        kind, t = m[0], m[1]
        if kind == CHI:
            out.extend((t, t + 1, t + 2))
        elif kind == PONG:
            out.extend((t, t, t))
        else:
            out.extend((t, t, t, t))
    out.extend((pair_tile, pair_tile))
    return out


# ---------------------------------------------------------------------------
# 普通役
# ---------------------------------------------------------------------------

def _detect_yakus(melds, pair_tile, counts, meld_count, is_menzen,
                  is_tsumo, is_riichi, is_ippatsu, is_double_riichi,
                  seat_wind, round_wind, is_chiitoi_shape, tenpai):
    """返回成立的役名列表。"""
    yakus = []

    if is_riichi:
        yakus.append("立直")
    # 双立直不与立直叠加（不是 1+2=3 番；它是 2 番，取代立直）。
    if is_double_riichi:
        yakus.append("双立直")
    if is_ippatsu:
        yakus.append("一发")
    # 门前清不是独立役，只有「门前清自摸」才成役（ron 时不算）。
    # 2026-11-05 修正：旧实现无条件加，等于所有门清荣和白送 1 番。
    if is_menzen and is_tsumo:
        yakus.append("门前清")

    if is_chiitoi_shape:
        yakus.append("七对子")
    else:
        if Y.is_tanyao(melds, pair_tile):
            yakus.append("断幺九")
        # 役牌（三元牌：白/发/中；场风；自风，连风牌可叠加）
        for m in melds:
            mkind, mt = m[0], m[1]
            if mkind == CHI:
                continue
            if mt == 31:
                yakus.append("役牌:白")
            elif mt == 32:
                yakus.append("役牌:发")
            elif mt == 33:
                yakus.append("役牌:中")
            if round_wind is not None and mt == round_wind:
                yakus.append("役牌:场风")
            if seat_wind is not None and mt == seat_wind:
                yakus.append("役牌:自风")
        if all(m[0] != CHI for m in melds):
            yakus.append("对对和")
        if Y.is_iippekou(melds, is_menzen, pair_tile):
            yakus.append("二盃口")
        elif Y.is_ittou(melds, is_menzen):
            yakus.append("一盃口")
        if Y.is_pinfu(melds, pair_tile, is_menzen, seat_wind, round_wind):
            yakus.append("平和")
        if Y.is_sanankou(melds):
            yakus.append("三暗刻")
        if Y.is_sanshoku(melds):
            yakus.append("三色同顺")
        if Y.is_ittsu(melds):
            yakus.append("一气通贯")
        if Y.is_itttsu(melds):
            yakus.append("三色同刻")
        if Y.is_junchan(melds, pair_tile, meld_count):
            yakus.append("混全带幺九")
        elif Y.is_chunchan(melds, pair_tile, meld_count):
            yakus.append("纯全带幺九")
        if _is_junchan_or_koutou(melds, pair_tile):
            yakus.append("混老头")
        if _is_all_honors(melds, pair_tile):
            yakus.append("字一色")
        elif Y.is_honitsu(melds, pair_tile):
            yakus.append("混一色")
        elif Y.is_chinitsu(melds, pair_tile):
            yakus.append("清一色")

    return yakus


def _is_all_honors(melds, pair_tile):
    return all(is_honor(t) for t in _all_tiles(melds, pair_tile))


def _is_junchan_or_koutou(melds, pair_tile):
    """混老头（koutou）：全老头牌 + 字牌。"""
    has_honor = False
    for m in melds:
        kind, t = m[0], m[1]
        if kind == CHI:
            return False
        if is_honor(t):
            has_honor = True
        elif not is_terminal(t):
            return False
    if is_honor(pair_tile):
        has_honor = True
    elif not is_terminal(pair_tile):
        return False
    return has_honor


# ---------------------------------------------------------------------------
# 顶层算分
# ---------------------------------------------------------------------------

def evaluate(melds, pair_tile, counts, meld_count, is_menzen,
             is_tsumo, is_riichi, is_ippatsu, is_double_riichi,
             seat_wind, round_wind, is_chiitoi_shape,
             dora_count=0, aka_count=0, ura_dora_count=0,
             is_dealer=False, tenpai=False, win_tile=None, win_meld=None):
    """算一副和了的分。

    参数
    ----
    melds: [(kind, tile) 或 (kind, tile, concealed_bool), ...]，共 4 组
    pair_tile: 雀头牌 id
    counts: 34 维完整计数（含副露牌与雀头），用于七对/国士判定
    meld_count: 副露组数
    is_menzen: 和了者是否门前（含立直）
    is_tsumo: 是否自摸
    is_riichi / is_ippatsu / is_double_riichi: 场面标志
    seat_wind / round_wind: 自风、场风 tile id
    is_chiitoi_shape: 是否七对子型
    dora_count / aka_count / ura_dora_count: 宝牌/赤/里宝牌计数
    win_tile: 和了牌 tile id（供符的两面听/边张/嵌张/单骑判定与平和两面检查）
    win_meld: 和了牌所属面子 (kind, start)，供 compute_fu 2 符判定

    返回 ScoreResult。无役且非役满时 is_valid=False。
    """
    yakuman = yakuman_multiplier(melds, pair_tile, counts, meld_count)
    if yakuman:
        base_pts = RS.limit_points(yakuman)
        pts = (base_pts * 3) // 2 if is_dealer else base_pts
        names = ["役满" if yakuman == YAKUMAN_1 else "双倍役满"]
        return ScoreResult(names, YAKUMAN_HAN.get(yakuman, 13), 0, pts,
                           yakuman, is_menzen)

    is_pinfu = (not is_chiitoi_shape
                and Y.is_pinfu(melds, pair_tile, is_menzen, seat_wind, round_wind,
                               win_tile=win_tile, win_meld=win_meld))
    yakus = _detect_yakus(melds, pair_tile, counts, meld_count, is_menzen,
                          is_tsumo, is_riichi, is_ippatsu, is_double_riichi,
                          seat_wind, round_wind, is_chiitoi_shape, tenpai)

    han = 0
    is_open = not is_menzen
    for y in yakus:
        han += YAKU_HAN.get(y, 0)
        # 喰下（RULES.md §7.4）：副露时该役 -1 或 -2 番。
        if is_open and y in YAKU_HAN_OPEN_REDUCED:
            han -= YAKU_HAN_OPEN_REDUCED[y]
    han += dora_count + aka_count + ura_dora_count

    if han == 0:
        fu = compute_fu(melds, pair_tile, is_menzen, seat_wind, round_wind,
                        is_pinfu=False)
        return ScoreResult([], 0, fu, 0, 0, is_menzen)

    # 符 20 / 25 需要翻符才成役
    if is_chiitoi_shape:
        fu = 25
    else:
        fu = compute_fu(melds, pair_tile, is_menzen, seat_wind, round_wind,
                        is_pinfu=is_pinfu, is_tsumo=is_tsumo,
                        win_tile=win_tile, win_meld=win_meld)

    # 符翻：符 20 的番必须 >= 2 翻才成立；符 25 的 >= 2 翻
    if fu == 20 and han < 2 and not is_riichi:
        return ScoreResult([], 0, fu, 0, 0, is_menzen)
    if fu == 25 and han < 2:
        return ScoreResult([], 0, fu, 0, 0, is_menzen)

    if is_chiitoi_shape:
        fu = 25
    key_fu = 25 if is_chiitoi_shape else fu

    # 满贯以上按标准立直麻将番数梯度结算（不再 5 番封顶）
    if han >= 13:
        pts = 48000 if is_dealer else 32000   # 累计役满
    elif han >= 11:
        pts = 36000 if is_dealer else 24000   # 三倍满
    elif han >= 8:
        pts = 24000 if is_dealer else 16000   # 倍满
    elif han >= 6:
        pts = 18000 if is_dealer else 12000   # 跳满
    elif han == 5:
        pts = 12000 if is_dealer else 8000    # 满贯
    else:
        pts = RS.han_fu_points(key_fu, han, is_dealer=is_dealer)
    return ScoreResult(yakus, han, key_fu, pts, 0, is_menzen)
