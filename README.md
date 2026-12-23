# MPMLab

映像制作向けの GPU MPM ソルバー。C++17 / CUDA、SI 単位。

現在は第 1 段階で、密格子の砂ソルバーだけが動く。これは後で作る疎格子版の正解データになる。

## ビルドとテスト

Visual Studio 2022 (C++)、CMake 3.24 以降、CUDA Toolkit が必要。CUDA がなければ CPU 参照版だけをビルドする。

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## 実行

```powershell
.\build\Release\mpmlab.exe --backend cuda --dx 0.01 --frames 48 --out out
.\build\Release\mpmlab.exe --backend cuda --frames 96 --out out --resume out\state.0048.mpm
```

0.4 × 0.8 × 0.4 m の砂柱が崩れる。`--dx 0.01` で約 102 万粒子。フレームごとに位置と速度の PLY、24 フレームごとに再開用の全状態を保存する。CPU 参照版は 1 スレッドで遅いので、確認には既定の `--dx 0.02` 以上を使う。

## モデル

- MLS-MPM、APIC、二次 B スプライン（27 節点）、float の加算
- 砂: Hencky 弾性と Drucker-Prager 降伏条件 (Klar et al. 2016)、体積補正 (Tampubolon et al. 2017)
- 時間刻み: 弾性波と粒子速度の合計が 1 ステップで 0.4 セルを超えないように決める
- 床と壁: 分離できるクーロン摩擦

既定のヤング率 1 MPa は計算時間のために実際の砂粒より柔らかくした値。見た目には主に摩擦角が効く。

## テストの内容

SVD、降伏条件、体積の保存、運動量と角運動量の保存、自由落下、摩擦角と広がりの関係、解像度による広がりの変化、途中再開の一致。CUDA 版では CPU との位置の差も調べる。CUDA の原子加算は順序が決まらないので、実行ごとに下位の桁が変わる。

## 次の段階

1. 疎格子と粒子の並べ替え（目標 1,000 万粒子以上）
2. 動くメッシュの SDF との衝突
3. OpenVDB と粒子キャッシュの出力
4. 雪、泥、水、材料間の連成
