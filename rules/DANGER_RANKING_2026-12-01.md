=== 对手立直下各牌危险度（top 10）===
  tile 15 danger=0.2857
  tile 18 danger=0.2627
  tile 30 danger=0.2312
  tile 25 danger=0.2295
  tile 23 danger=0.2163
  tile 20 danger=0.2112
  tile 16 danger=0.2021
  tile  3 danger=0.1964
  tile 26 danger=0.1916
  tile 29 danger=0.1882

=== 决策对比 ===
  候选弃牌 14 张: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
  danger 最高牌 tile 15 danger=0.2857  在候选里: False
  lam=0.0 (不接danger): 弃 9
  lam=5.0 (接danger):   弃 9
  决策是否改变: False

=== danger 扣减对候选 logit 的影响（lam=5.0）===
  弃  0: danger=0.0365 扣减=0.1826
  弃  1: danger=0.0800 扣减=0.4002
  弃  2: danger=0.1800 扣减=0.9000
  弃  3: danger=0.1964 扣减=0.9819
  弃  4: danger=0.1330 扣减=0.6652
  弃  5: danger=0.1358 扣减=0.6788
