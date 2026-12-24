# 理論ノート

MPMLab で使っている式と、その式を選んだ理由を残す場所です。
**実装を変えたら、同じコミットでここも直します。** 単位はすべて SI です。

| ノート | 内容 | 対応するコード |
|---|---|---|
| [01-mpm.md](01-mpm.md) | MLS-MPM の1ステップ、時間刻み | `kernels.h`, `solver.cpp`, `solver.cu` |
| [02-materials.md](02-materials.md) | 砂・雪・泥・水の構成則 | `materials.h` |
| [03-water-sand.md](03-water-sand.md) | FLIP の水と MPM の砂の連成 | `water.cpp` |
| [04-rigid-coupling.md](04-rigid-coupling.md) | 剛体との双方向衝突 | `body.h`, `body.cpp` |
| [05-porewater-and-foam.md](05-porewater-and-foam.md) | 砂の中の水と白泡 | `water.cpp` |

各ノートの「限界」の節には、今の式では表せない現象を書きます。
