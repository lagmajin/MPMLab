# MPMLab

映像制作向けの GPU MPM ソルバー。C++17 / CUDA、SI 単位。

材料は砂、雪、泥、水。粒子ごとに材料を持ち、混在できる。CUDA 版は疎格子、CPU 版は密格子の参照実装で、同じ計算カーネルを使う。CUDA 版は Windows (Visual Studio 2026、CUDA 13.2) でのビルドと、CPU 上の模擬実行による検証まで済んでいる。[足跡の比較実験](docs/footprint.md) では RTX 4070 Ti で砂と3種類の雪の圧密・硬化・飛散と実行時間を測定した。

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

0.4 × 0.8 × 0.4 m の砂柱が崩れる。`--material snow` などで材料を変え、`--material all` で 4 本の柱を同時に崩す。1 本なら `--dx 0.01` で約 102 万粒子。フレームごとに位置、速度、材料番号の PLY、24 フレームごとに再開用の全状態を保存する。CPU 参照版は 1 スレッドで遅いので、確認には既定の `--dx 0.02` 以上を使う。

動くメッシュとの衝突は `--collider` と `--motion` で指定する。

```powershell
.\build\Release\mpmlab.exe --backend cuda --collider ball.obj --motion ball.txt --collider-friction 0.6
```

- メッシュは閉じた OBJ で、厚みは `dx` の 2 倍以上にする。単位は m。`dx` 間隔の SDF に変換する。
- 動きは 1 行 1 キーのテキスト: `時刻 tx ty tz qx qy qz qw`。`#` 以降はコメント。キーの間は線形と球面線形で補間し、範囲外では端の姿勢で止まる。
- チェックポイントに衝突物は入らない。再開時も同じ引数を付ける。
- 変形するメッシュには未対応。API では剛体を 4 個まで置ける。

## 動画

雪、泥、砂の順に、同じ塊を同じ球へ落とす。計算も描画も CUDA で行う。描画はパストレースで、密度の等値面を直接たどる。

```powershell
.\build\Release\mpmfilm.exe --out film.mp4
```

既定は 1280 × 720、30 fps、1 材料 3 秒、0.4 倍速、約 89 万粒子、1 画素 48 サンプル。法線、奥行き、色を手がかりにするデノイザー (a-trous) が既定で動く。止めるには `--no-denoise` を付ける。

雪煙と砂ぼこりは、衝突面の近くと大きく裂けた場所の、外へ開けた表面から出る。空気抵抗と渦のある流れで漂い、体積として太陽光を散乱する。見た目のための粒で、ソルバーの質量や力には影響しない。止めるには `--no-dust` を付ける。

ビルド、CUDA のテスト、動画の描画をまとめて行うには `run_gpu.ps1` を使う。記録は `gpu_run.log` に残る。

```powershell
.\run_gpu.ps1 -Quick   # 小さな動画で確認
.\run_gpu.ps1
````ffmpeg` が PATH になければ、代わりに連番の PPM を書き出す。Visual Studio では `mpmfilm` が既定の起動プロジェクトになる。

## 波と砂の城

![波が砂の城を崩す](docs/castle.jpg)

```powershell
.\build\Release\mpmcastle.exe --out castle.mp4
```

砂は MPM、水は FLIP で計算し、互いに力を渡す。水の計算は [ShaderLabLiquid](https://github.com/lagmajin/ShaderLabLiquid) の `Breaker` の方式を、格子幅と領域を変えられる形で移したもの。`--backend cuda` でも水だけは CPU で動く。

- **抗力**: 水の格子の各面で、水と砂の相対速度を陰的に近づける。水が失った運動量は、そのまま砂の粒子に渡る。
- **浮力**: 水に浸かった砂粒に加える。水への反作用は省く。
- **湿り**: 湿った砂は粘着力で壁を保つ。間隙の約 1/4 が水のときに最も強く、乾くか水没すると失う。水に浸かると約 0.15 秒で飽和へ近づく。
- **簡略化**: 砂の隙間の体積は水の圧力計算に入れていない。砂の中を流れる水の圧力と、毛管で吸い上がる水も計算しない。水面の屈折と吸収は描くが、水底の集光模様は出ない。

## 沈む球と雪の跡

![沈む球](docs/balls.jpg)

`mpmdrop` は、重い球(石ほどの密度)と軽い球(木ほどの密度)を、雪と砂の床へ
投げ込みます。球は材料を押し、材料に押し返されます。

```
mpmdrop --out drop.mp4          (CUDA)
mpmdrop --backend cpu --dx 0.018 --width 854 --height 480 --samples 16 --fps 24
```

方式は [docs/theory/04-rigid-coupling.md](docs/theory/04-rigid-coupling.md) にあります。

## モデル

- MLS-MPM、APIC、二次 B スプライン（27 節点）、float の加算
- 砂: Hencky 弾性と Drucker-Prager 降伏条件 (Klar et al. 2016)、体積補正 (Tampubolon et al. 2017)
- 雪: 固定コロテーション弾性、伸縮の限界、塑性圧縮による硬化 (Stomakhin et al. 2013)
- 泥: ビンガム流体。降伏応力より弱い力では固まり、超えると粘性で流れる
- 水: 弱圧縮の Tait 圧力と粘性。引っ張りには抵抗しないので、しぶきは離れる
- 混在: 同じ格子で押し合う。接触面は滑らない。砂に水がしみ込む効果や、濡れによる固さの変化は計算しない
- 時間刻み: 弾性波と粒子速度の合計が 1 ステップで 0.4 セルを超えないように決める
- 初期配置: 1 セル 8 粒子を、それぞれの区画の中で一様乱数に置く。規則的に並べると、材料が伸びたときに放射状の筋が出る。解像度を上げても消えない
- 床、壁、衝突物: 分離できるクーロン摩擦。格子で速度を直し、残っためり込みは粒子を押し出して消す

既定のヤング率 1 MPa は計算時間のために実際の砂粒より柔らかくした値。見た目には主に摩擦角が効く。

硬化した雪は波が速く、時間刻みが細かくなる。これを抑えるため、硬化は 4.5 倍で打ち切る。

## OpenVDB 出力

`-DMPMLAB_ENABLE_VDB=ON` でビルドし、実行時に `--vdb` を付ける。vcpkg を使う場合:

```powershell
vcpkg install openvdb:x64-windows
cmake -S . -B build -DMPMLAB_ENABLE_VDB=ON -DCMAKE_TOOLCHAIN_FILE=<vcpkg の場所>/scripts/buildsystems/vcpkg.cmake
```

- `density`: 密度の比。1 が静止時の密度
- `density_0` など: 材料ごとの密度。番号は PLY の材料番号と同じで、`--material all` では 0 砂、1 雪、2 泥、3 水
- `v`: 速度 (m/s)

ボクセルの間隔は `dx`。値は節点上にあり、座標は m。

## GPU のメモリ

- 4³ 節点のブロックのうち、粒子が触れるものだけを毎ステップ確保する。領域の広さで増えるのは 1 ブロック 4 バイトの表だけ。
- 32 ステップごとに粒子をブロック順に並べ替える。属性を 1 つずつ移すので、作業領域は 1 粒子 40 バイトで済む。
- 1 粒子は作業領域込みで 148 バイト、1,000 万粒子で約 1.5 GB。格子は 1 ブロック 1 KB。
- 出力の粒子の順番は、並べ替えに関係なく常に同じ。

## テストの内容

SVD、降伏条件、体積の保存、運動量と角運動量の保存、自由落下、摩擦角と広がりの関係、解像度による広がりの変化、途中再開の一致、疎格子と密格子の一致、SDF の精度、動く板とコンベヤーとの衝突、泥のせん断応力、水面の高さ、材料ごとの崩れ方の違い、4 材料の衝突での運動量保存、水から砂へ渡る運動量、水槽の水面、湿った砂の壁。OpenVDB を有効にすると、書いたファイルの読み戻しも調べる。CUDA 版では CPU との位置の差も調べる。CUDA の原子加算は順序が決まらないので、実行ごとに下位の桁が変わる。

## 次の段階

1. 実際の GPU での動作確認と速度測定、水の CUDA 化
2. 砂の隙間を流れる水 (間隙水圧、しみ出し)
3. 砂や雪から物体への反力 (沈む球、足跡)
4. PyroLab の気流との連携

[新雪の結合破壊・再結合と飛散粒子の超解像](docs/footprint.md#新雪の結合破壊と粉雪の飛散) では、未学習の足型で物理式とニューラル復元を比較した。

[飛散・着地をMPMへ戻す実験](docs/footprint.md#粉雪をmpmへ戻す双方向連成) では、物理式で粉雪を復元し、質量と線形運動量の交換、CUDAの集計と並べ替えの費用を検証した。

[雪の時間刻みのGPU管理と疎格子の差分更新](docs/footprint.md#時間刻みのgpu管理と疎格子の差分更新) は、粉雪の双方向連成を保ちながら、同期と有効リスト更新を別々に測る実験。
[雪のGPU実行と粉雪交換](docs/footprint.md#雪のgpu実行と粉雪交換) では CUDA Graph、GPU内の並べ替え、粉雪のGPU常駐を個別に検証した。
