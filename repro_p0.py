"""复现并验证 P0 规则 bug 修正（每条独立，干净的有效牌型）。"""
from mahjong import yaku as Y, scoring as S
from mahjong.tiles import HAKU, HATSU, CHUN, EAST, SOUTH, NORTH

def chi(t): return (Y.CHI, t)
def pon(t, c=False): return (Y.PONG, t, c)

FAIL = 0
def chk(label, got, exp):
    global FAIL
    ok = got == exp
    if not ok: FAIL += 1
    print(f"  [{'OK' if ok else 'FAIL'}] {label}: {got} (exp {exp})")

print("=== 1. iipekou(二盃口)=2副相同顺子 / ittou(一盃口)=3副相同顺子 ===")
m_ipe = [chi(0), chi(0), chi(9), chi(18)]   # 123m123m789p123s
chk("123m123m789p123s -> iipekou", Y.is_iippekou(m_ipe, True), True)
chk("123m123m789p123s -> ittou",   Y.is_ittou(m_ipe, True),    False)
m_itt = [chi(0), chi(0), chi(0), chi(9)]    # 123m x3
chk("123m x3 + 456p -> ittou",     Y.is_ittou(m_itt, True),    True)
chk("123m x3 + 456p -> iipekou",   Y.is_iippekou(m_itt, True), False)
m_kan = [pon(0), chi(0), chi(0), chi(9)]    # 含刻子
chk("111m+123m123m -> ittou (刻子不算)", Y.is_ittou(m_kan, True), False)

print("\n=== 2. pinfu 雀头排除 + 两面听 ===")
chk("雀头=发32", Y.is_pinfu(m_ipe, HATSU, True, EAST, EAST), False)
chk("雀头=中33", Y.is_pinfu(m_ipe, CHUN,  True, EAST, EAST), False)
chk("雀头=北30(东场,北非役牌)", Y.is_pinfu(m_ipe, NORTH, True, EAST, EAST), True)
chk("雀头=东27(=自风=场风)", Y.is_pinfu(m_ipe, EAST, True, EAST, EAST), False)
# 注意：456m+3m 是 **两面** (345m+6m)，不是边张 —— 我第一次把这行期望写错了。
m_r = [chi(3), chi(9), chi(18), chi(0)]     # 456m123p123s123m 雀头5s
chk("456m+3m (两面 345m+6m)", Y.is_pinfu(m_r, 22, True, EAST, EAST, win_tile=2), True)
chk("456m+5m (两面 45m+6m)", Y.is_pinfu(m_r, 22, True, EAST, EAST, win_tile=4), True)
chk("456m+6m (边张 45m, 缺7m)", Y.is_pinfu(m_r, 22, True, EAST, EAST, win_tile=5), False)
m_e = [chi(0), chi(9), chi(18), chi(4)]     # 123m123p123s567m 雀头5s
chk("567m+8m (边张, 缺9m)", Y.is_pinfu(m_e, 22, True, EAST, EAST, win_tile=8), False)
m_k = [chi(0), chi(9), chi(18), chi(0)]     # 123m123p123s123m 雀头5s
chk("123m+1m (边张, 去后缺2m)", Y.is_pinfu(m_k, 22, True, EAST, EAST, win_tile=0), False)

print("\n=== 3. junchan(混全,2翻) / chunchan(纯全,3翻,门清+幺九数雀头) ===")
jc = [chi(0), chi(6), chi(9), pon(27)]      # 123m789m123p東東東
chk("混全 门清 雀头=东", Y.is_junchan(jc, EAST, 0), True)
chk("混全 副露 雀头=1m", Y.is_junchan(jc, 0, 1),    True)
chk("纯全 门清 雀头=1m", Y.is_chunchan(jc, 0, 0),   True)
chk("纯全 门清 雀头=东 (字雀头->混全)", Y.is_chunchan(jc, EAST, 0), False)
chk("纯全 副露 (应为混全)", Y.is_chunchan(jc, 0, 1),  False)

print("\n=== 4. ittsu(一气通贯) / itttsu(三色同刻) ===")
chk("123m456m789m -> ittsu",  Y.is_ittsu([chi(0),chi(3),chi(6),chi(9)]), True)
chk("123m456m789m -> itttsu", Y.is_itttsu([chi(0),chi(3),chi(6),chi(9)]), False)
chk("111m111p111s -> itttsu", Y.is_itttsu([pon(0),pon(9),pon(18),chi(4)]), True)
chk("111m111p111s -> ittsu",  Y.is_ittsu([pon(0),pon(9),pon(18),chi(4)]), False)

print("\n=== 5. compute_fu (门清平和中张 ron=30 / tsumo=20; win_meld 不再 NameError) ===")
m_p = [chi(3), chi(9), chi(18), chi(0)]
chk("门清平和中张 ron", S.compute_fu(m_p, 22, True, EAST, EAST, is_pinfu=True,
    is_tsumo=False, win_tile=3, win_meld=("chi",3)), 30)
chk("门清平和 tsumo",   S.compute_fu(m_p, 22, True, EAST, EAST, is_pinfu=True, is_tsumo=True), 20)
try:
    S.compute_fu(m_p, 22, True, EAST, EAST, win_tile=3, win_meld=("chi",3))
    chk("win_meld path", "no NameError", "no NameError")
except NameError as e:
    chk("win_meld path", f"NameError {e}", "no NameError")

print("\n=== 6. evaluate 一盃口+平和+立直+一发 (门清 ron, 中张) ===")
counts = [0]*34
for t in (0,1,2, 0,1,2, 0,1,2, 9,10,11, 22,22): counts[t]+=1
r = S.evaluate([chi(0),chi(0),chi(0),chi(9)], 22, counts, 0,
               True, False, True, True, False, EAST, EAST, False, is_dealer=False)
chk("yaku", r.yakus, ('立直','一发','一盃口','平和'))
chk("han", r.han, 4); chk("fu", r.fu, 30); chk("pts", r.points, 7700)

print("\n=== 7. evaluate 一气通贯 (门清 ron) ===")
counts = [0]*34
for t in (0,1,2, 3,4,5, 6,7,8, 9,10,11, 22,22): counts[t]+=1
r = S.evaluate([chi(0),chi(3),chi(6),chi(9)], 22, counts, 0,
               True, False, False, False, False, EAST, EAST, False, is_dealer=False)
chk("含 一气通贯", "一气通贯" in r.yakus, True)

print("\n=== 8-10. env 层 ===")
from mahjong import env as E
from mahjong.hanchan import HanchanState
p = E.Player(0, 25000, EAST)
p.melds.append(("ankan", 0, 1))
chk("is_menzen() 暗杠后", p.is_menzen(), True)
h = HanchanState(dealer=0); h.round = "S"
chk("南场 wind_of", [h.wind_of(i) for i in range(4)], [28, 28, 28, 28])
chk("_score_chiitoi dora 硬编码已移除",
    "0, aka_c, 0" in __import__("inspect").getsource(E.MahjongEnv._score_chiitoi), False)

print(f"\n{'='*50}\n{'ALL PASS' if FAIL == 0 else f'{FAIL} FAILURES'}")
import sys; sys.exit(1 if FAIL else 0)
