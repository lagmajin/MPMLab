# 物理シミュレーション共通連携仕様 v0.1.0

対象は WindLab、ShaderLabLiquid、MPMLab、NeuralPhysicsLab。新規の連携と既存連携を変更する際の設計基準。現行ソルバーや保存データがすべて準拠しているという宣言ではない。API名は言語に依存しない論理名で、各言語の呼び出し規約・バイナリABIは別途定義する。

正本は WindLab の `docs/physics-interface.md`。他のリポジトリには同一版のコピーを置く。改訂時は正本で版を上げ、対象プロジェクトに同じ内容を反映し、SHA-256で照合する。個別の対応状況は各 AGENTS.md とアダプターの文書に書く。

## 1. 境界の設計

```text
各ソルバー固有の状態 → 出力アダプター → SIの場・粒子・表面・交換量 → 入力アダプター → 各ソルバー
```

内部のmm表現、格子単位、既存の軸、GPU配置、学習用正規化は維持できる。変換は境界で一度だけ行い、既存ファイルを暗黙に再解釈しない。必要な機能だけを宣言する。読み取り専用の風速供給に双方向連成やGPU対応を要求しない。

- **共通**　座標、時間、単位、ID、有効範囲、版、データ配置。
- **機能別**　場の参照、粒子、表面、保存量の交換、学習モデル、GPUバッファ。
- **実装別**　圧力反復数、粒子ソート、ネットワーク構造、描画設定など。共通の物理量と分ける。

## 2. 単位と名称

公開パラメータは英小文字の snake_case とし、物理量は下表の単位接尾辞を使う。場の記述子でも unit を明示し名前との不一致は拒否する。ベクトル・テンソルは成分ごとに同じ単位。無次元量には単位記号 `1` を使い、意味と範囲を記す。

| パラメータ例 | 単位・定義 |
|---|---|
| position_m, origin_m, spacing_m, diameter_m, depth_m | m。直径と半径、水深と標高を区別 |
| area_m2, volume_m3, span_m | m²、m³、2D断面の代表奥行き m |
| time_s, dt_s, valid_until_s | s。時刻と時間幅を区別 |
| velocity_m_s, acceleration_m_s2, gravity_m_s2 | m/s、m/s²。世界座標のベクトル |
| mass_kg, density_kg_m3 | kg、kg/m³。粒子真密度と材料のかさ密度は別名にする |
| force_n, impulse_n_s, force_density_n_m3 | N、N·s、N/m³ |
| pressure_pa, stress_pa, traction_pa | Pa。圧力の基準と応力符号を明示 |
| pressure_head_m, hydraulic_conductivity_m_s, permeability_m2 | 水圧水頭、透水係数、固有透過率。互換ではない |
| dynamic_viscosity_pa_s, kinematic_viscosity_m2_s | 粘度 μ、動粘度 ν=μ/ρ。有効粘性と分子粘性を区別 |
| surface_tension_n_m, temperature_k, energy_j, heat_flux_w_m2 | N/m、K、J、W/m² |
| angle_rad, angular_velocity_rad_s, velocity_gradient_s_inv | rad、rad/s、1/s。UIの度は境界で変換 |
| drag_coefficient, friction_coefficient, porosity, saturation, volume_fraction | 無次元。後ろ3つは [0,1]。飽和度は間隙体積、体積率は指定したセル体積が分母 |
| deformation_gradient, volume_ratio | 無次元。J=det(F)。全変形と弾性成分を区別 |

圧力は圧縮を正とし、`absolute / gauge / excess` と基準圧または基準場を明示。Cauchy応力は引張正、静水応力は −pI。水頭から圧力への換算は同じ基準で Δp=ρ|g|Δh。長さ倍率が0.001なら面積は10⁻⁶、体積は10⁻⁹。格子速度は各軸の Δx/Δt を掛けて物理速度にする。

## 3. 座標・時刻

世界座標は右手系、+Zが上、XYが水平。軸の実際の向きと原点はシーンが指定する。重力はシーン値を共有し、例は (0,0,−9.81) m/s²。風速は吹いていく方向で記録し、気象の「吹いてくる方位」は方位基準とともに変換する。

- 位置は `world = origin + R × (scale × local)`。R は直交回転、det R=+1。並進は点だけに適用する。速度は単位換算後に R、同じ基底を持つ二階テンソルは R T Rᵀ。異なる参照配置を持つ F は空間側と材料側をそれぞれ回す。移動座標系は基準速度・回転を含めて世界速度に戻す。
- MPMLabのY上向きでローカル+Xを世界+Xに合わせる例は `(x,y,z) → (x,−z,y)`、逆は `(X,Y,Z) → (X,Z,−Y)`。単純なY/Z交換は鏡映。既存シーンの向きに応じ原点と回転を設定する。
- 2Dは `axes`、省略軸の扱い（例は一様）、面外成分の有無を明示。体積や総力を求める場合は正の span_m が必要。厚み不明を勝手に1 mとしない。
- 基準時刻はシーン開始0秒。交換区間は [t,t+dt)、dt>0。積分刻み、交換間隔、出力FPSは独立。サブステップの総和を交換幅に合わせ、区間末尾は必要に応じ短縮する。瞬時値・区間平均・区間積算を区別する。時間補間は hold、linear、exact のいずれかを宣言し、有効範囲外は既定でエラー。

## 4. APIとパラメータ

共通関数に物質のリストを増やし続けず、対象をIDと物性・形状・機能で渡す。砂や雪を示すラベルはプリセット名として使用できる。呼び出す前に実際の数値と単位へ展開し、既定値を含む確定設定を保存する。

| 論理操作 | 入力 → 出力 | 条件 |
|---|---|---|
| describe | provider → version, capabilities, fields, parameter_specs | 単位・型・既定値・制約を公開 |
| sample / sample_batch | field_id, positions_m, time_s → values, status | バッチは入力順を保持。範囲外、固体内、欠損を区別 |
| particles | time_s → id, position_m, velocity_m_s, mass_kg, attributes | IDは並べ替えに不変。分割・合体は新IDと親IDを記録 |
| surface | time_s → position_m, normal, area_m2, velocity_m_s | 法線は対象物から周囲へ向く単位ベクトル |
| advance | time_s, dt_s, inputs → next_state, diagnostics | 進めた時刻と実際のサブステップ数を返す |
| accumulate / consume | exchange_id, interval, source_id, target_id, deltas → receipt | 区間・IDごとに一度だけ適用。重複は拒否 |

各パラメータの定義には `name, type, unit, required, default, range, description` を記す。必須値に暗黙の既定を設けない。例えば粒子の抗力は `wind_velocity_m_s, particle_velocity_m_s, diameter_m, medium_density_kg_m3, dynamic_viscosity_pa_s` を受け `force_n` を返す。粒子質量で割るのは加速度が必要な側。球形でない場合は投影面積・姿勢・抗力則を別の機能として宣言する。

設定の分類は `scene`（座標と重力）、`materials`（物性）、`geometry`、`coupling`、`solver`、`model`、`render`。用途固有の拡張は `extensions.<project>` 以下。未対応の必須機能、未知の共通キー、NaN、無限大、範囲違反はキー名・期待値・実値を添えて拒否する。欠損を物理的なゼロで代用しない。

## 5. 場・バッファ

場には識別子、時刻、単位、成分順、世界原点、格子間隔、サンプル位置、形状、型、バイト順、バイトストライド、マスク・境界規則を持たせる。原点は外側の格子角。0始まりのセル中心は origin+(i+0.5)Δx。節点は iΔx、MAC面中心は法線方向のみ整数位置。異なる位置の成分は別記述子にする。

次は WindLab の既存 `results/wind.f32` を記述するTOML例。既存バイナリ自体にヘッダーはない。規則格子は世界軸に整列済み。

```toml
version = "0.1.0"
field_id = "air.velocity_m_s"
unit = "m/s"
time_s = 4.12
time_mode = "exact"
axes = ["x","z","component"]
components = ["x","z"]
omitted_axis = "uniform_y"
missing_component = "zero_y"
origin_m = [0.0,0.0,0.0]
spacing_m = [0.05,0.05]
location = "cell_center"
shape = [240,96,2]
dtype = "float32"
byte_order = "little"
strides_bytes = [4,960,92160]
storage = "file"
path = "wind.f32"
interpolation = "bilinear_clamp_edge_centers"
outside = "error"
solid_mask = "z <= 0 or (x-3.6)^2 + z^2 <= 0.8^2"
```

マスク式は人向けの説明であり、任意の式を実行しない。自動交換では形状記述子またはマスク場のIDを渡す。CPU/GPUの借用ビューでは device、所有者、読み書き権限、有効期限、生成完了イベントと解放条件を明示。ポインター値をファイルに保存しない。CUDA、D3D12等の同期はバックエンド側が担い、異なるストリームで完了前に読まない。転送やCPU同期を発生させる場合は計測に残す。

## 6. 連成と保存則

一方向、反作用の記録のみ、双方向適用済みを明示する。ソルバー間で同じ時点の状態を読み、相互作用を一箇所で評価し、区間ごとに集計して反映する。遅延や反復補正を入れる場合は時刻と収束条件を記録する。

- AがBへ与える力 F が一定なら Bの力積は +FΔt、Aには −FΔt。応力ベクトルは面積を掛けて力にする。格子の平均力密度は力積/(体積×交換幅)。配分重みの総和は1。重力、固定壁、外部流入は外力・外部収支として別集計する。
- 例として2 Nを0.01秒加えると0.02 N·s。質量0.5 kgなら速度差0.04 m/s。反作用を0.002 m³へ一様に入れると−1000 N/m³。力積に再び時間幅を掛けない。
- 質量移動は質量と運動量を対で渡す。移動する質量Δmの輸送速度を u とすれば輸送運動量はΔm u。抗力由来の力積と二重加算しない。熱連成時には移動エネルギーと潜熱の基準も記す。

## 7. 学習モデル、検証、移行

- 学習モデルの入出力は同じ境界契約を使う。内部の正規化だけを学習側が担当する。特徴順、入力単位、平均・尺度、履歴時刻、座標、境界、学習範囲、モデル版、外挿時の動作を重みと対応付ける。物理計算に戻す前に逆変換と保存量を検査する。
- 接続時は既知の点・速度・重力・応力を往復させる。例としてローカル (1,2,3) mm は原点ゼロで世界 (0.001,−0.003,0.002) m。水頭1 mmはρ=1000 kg/m³、|g|=9.81 m/s²で9.81 Pa。2分割した時間積分で総力積が変わらないことを確認する。
- CPU/GPUの誤差は量ごとに単位付き絶対許容値と相対許容値を事前に定める。格子・時間刻み・乱数・条件を揃え、物理量、収支、計算時間、必要に応じ画像を比較する。学習時に見た条件と未学習条件を分ける。
- v0.xでは minor が異なるときに明示変換を要求する。patch は意味を変えない訂正のみ。新しい単位・軸・意味を旧名のまま上書きしない。旧書式には変換表と対応版を付け、現行の既定挙動を不用意に変えない。
