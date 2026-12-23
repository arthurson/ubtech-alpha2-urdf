# alpha2_description

> 語言：[English](README.md)｜繁體中文（本檔）

UBTECH Alpha 2 嘅標準 URDF（20 粒轉向關節、21 條 link），由
`alpha2_21parts.zip`（OBJ 散件）同 PC 軟件嘅 `alpha2.FBX`／`alpha2.xml` 起出嚟。

- 座標：REP-103（x 前、y 左、z 上），米制，`base_link` = 身體（bady1）轉軸。
- 零位 = PC 軟件模型位（企直、手垂低）。q=0 嗰陣全部 link frame 同 `base_link` 同向，坐喺舵機轉軸上。
- 散件擺位：OBJ 散件本身唔係砌好位；每件對返 FBX 同名／同頂點序 mesh 精確映射（殘差 0.001 mm）。每隻腳得兩粒細散件要用 affine fit。
- 關節軸：嚟自 `alpha2.xml` 嘅 `<Axis>`；PC 軟件（UBXRobot3DView.dll）將佢編成 Euler channel（1x+2y+3z）再套落 FBX node，啱啱出返呢度用嘅軸（head_yaw 係繞住 parent 垂直軸）。
- 舵機角度 ↔ q（嚟自 UBXRobot3DView.dll）：rotation_deg = servo_angle_deg + Offset（alpha2.xml）。URDF 用單一有效 offset：有效 offset = q_init_deg − pc_init_angle；pc_offset 只係 PC 軟件參考，唔再有 urdf_offset override。即係 q_rad = radians(servo + 有效 offset)；servo = −有效 offset（= pc_init_angle − q_init_deg）嗰陣 q = 0。頭上下（20 號舵機）q_init −15° @ servo 120 → 有效 offset −135°。關節限位 = 實測舵機行程（ubtech-open-alpha2 嘅 `SERVO_CALIBRATION`，同 ubtech-open-lynx 一模一樣）：下限 = min+有效 offset，上限 = max+有效 offset。預設企姿（servo = InitAngle）即係 `config/servo_map.yaml` 嘅 q_init：手臂向兩邊打開（膊頭 roll ±90 度），髖／膝微曲，腳板貼地。
- 仲係 placeholder：慣量（總共 2.3 kg（maintainer 講）。實數：20 粒舵機當質點放喺各自轉軸（child link 入面；2、3、5、6、17、18、19、20 號：每粒 40.3 g，8 kg*cm 死點扭力；1、4、7–16 號：每粒 52.8 g，20 kg*cm 死點扭力）加 3 粒 50 g 18650 喺 base_link。淨低 1.194 kg（殼、主板、線）按凸包體積分。舵機本體放喺轉軸，唔係放真重心；主板無獨立建模），速度 5 rad/s（effort = 舵機死點扭力，maintainer 確認過：輕舵機 8 kg*cm = 0.785 N*m，重舵機 20 kg*cm = 1.961 N*m；無扭力－速度曲線，即係郁緊嗰陣實際扭力會細啲）。方向：PC 軟件淨係用 alpha2.xml `<Axis>` 嘅正負號表達（成份 PC 軟件檔都無獨立方向欄）；正 =（servo + 有效 offset）繞住嗰條軸右手旋轉（LibFBX 用 Autodesk FBX SDK）。同預設企姿下「腳板貼地／膝頭向前」對過；硬件上未量過。
- 外觀 mesh：全解像 OBJ＋原 vertex 色焗入逐色 mtl（源幾何，只搬入 link frame，無減面）；碰撞 = 凸分解（CoACD，每條 link 最多 8 件凸包，合共 160 件，箍死喺外觀 mesh 包圍盒，腳底同外形尺寸跟足外觀）。
- 睇：`ros2 launch urdf_launch display.launch.py urdf_path_or_xacro:=<path>/urdf/alpha2.urdf`（package:// URI 要個 package 喺 path 上先得）。

## 加咗嘅 frame／檔
- `base_footprint`（root；PC 軟件預設企姿下 base_link 正下方地面點，高度 0.2206 m = 外觀 mesh 最低點；零位嗰陣腳離地 2 mm）、`r_sole_frame`／`l_sole_frame`（每隻腳板平面中心）、`r_hand_tip`／`l_hand_tip`（零位嗰陣手 link 最低點）。固定關節，無質量。
- `config/alpha2.srdf`：planning group（right_arm、left_arm、right_leg、left_leg、head、arms、legs、whole_body）、group state（`zero`、`default_stance` = PC 軟件預設企姿），以及由凸包件得出嘅碰撞豁免表：20 對相鄰、2 對預設重疊、83 對喺關節限位內隨機抽 10,000 次都唔撞（105 對保持啟用）。無定義 virtual joint。
- `launch/display.launch.py`＋`rviz/alpha2.rviz`：robot_state_publisher＋joint_state_publisher_gui＋RViz2。無喺真 ROS／RViz 跑過（build 環境無裝 ROS）；URDF 改用 offscreen renderer 驗（同樣解 package:// URI、mesh 色、TF frame：零位、預設企姿、六個官方動作、由下影腳底）。
- 用 202 個官方 `.ubx` 動作測過（限位、方向、自撞、掂地）：結果喺傾計度；script 無收錄。
- `camera_link`／`camera_optical_frame`：頭正面細圓圈鏡頭中心（head_pitch_link 入面 x=0.053、z=0.04937）；內參未知。部機無 IMU，得頭主板上一粒平放嘅加速度計：`accel_link`（釘死喺 head_pitch_link，軸同頭 frame 同向，位置當咗頭 link 質心）。
- 電池模型（base_link inertial）：3 粒直立 18650（18.3 x 65 mm，每粒 50 g）喺背脊排一橫，中心 x=−0.026、y=−0.0183／0／+0.0183、z=0.062（base_link 入面）。位置係估唔係量；知實數請改 base_link inertial 註解／數值。

## 網頁 UBX 播放器
- 瀏覽器開 https://arthurson.github.io/ubtech-alpha2-urdf/web/ubx-player.html：揀 `actions/` 入面 202 招任何一招（中英文名，有配樂）或上載自己嘅 `.ubx`；成副 URDF mesh 3D 即時播。
- 完全離線：一次過揀成個 `alpha2_description` 資料夾就得——mesh、動作、manifest、歌全部本地直讀，`file://` 雙擊開都用到。有網（http/https）時資料夾格會收埋，直接由 `../actions`／`../meshes` 讀。
- 播放：播／停／循環／靜音、0.5x–2x 速度、拖軸 seek；配樂跟真機獨立 clock 排播；多 track `.ubx` 跟官方播放流程（leaf 鏈：gate／Loop／跳 track／跨 track 續接），亦可揀單條 track 睇；時長嚟自 `actions/meta.json`（重算：`web/tools/make_meta.mjs`）。
- 視角：前／後／左／右／頂／底／⌂ 預設，拖轉＋碌 zoom；20 粒舵機 slider（校準範圍或「官方行程」按鍵）、回中／零位、關節資料表。
- 腳部錨定（預設關）：支撐腳＝鞋底較低嗰隻（2cm 遲滯）；pitch 跟支撐腳，roll 鏡像外傾會抵銷、否則跟最平嗰隻（好似「飛昇上神」呢類姿勢都保持企直）；用鞋底最低角貼地，唔會插穿地面。播片時平滑郁動（每幀上限 3cm），seek／拖軸／手擺即刻對位。
- 質心標記（預設關；頂部「質心」掣開關）：橙點＋垂直投影線＋地面錐（跟參考 a2 viewer 同款，熄 depth test）。
- 世界位移 root motion：`.ubx` 本身冇 root 位移（得關節角），所以世界郁動由動作數據反推（腳鎖：貼地腳喺身框嘅飄移 → 機身郁）——行路／轉身跟數據；官方轉身動作（實機 45°）加 45° 校準，按腳部活動量分佈（腳未郁唔會郁）。
- FrontStand／BackStand：一開始瞓低（BackStand 面向上、FrontStand 面向下），用身體接觸點貼地；起身角度由動作本身嘅活動量帶動，冇固定時間表。
- IK（預設開）：頂部撳「IK」，拖手／腳嘅藍色控制點，阻尼最小二乘（數值 Jacobian、夾關節範圍、奇異位多起點）即時解，20 條 slider 跟住更新；拖綠色骨盆控制點＝拖身體：雙腳釘地，拖前後左右、Shift＋拖升降、Alt＋拖鞠躬／側傾，雙腿自動解 IK、鞋底保持水平，超出可達範圍會自動收窄；拖緊會暫停播放。
- 手機／平板（≤820px 闊）：頂 bar＋動作／舵機 drawer、playbar 變兩行、直向鏡頭自動拉遠。頂欄亦有語言／光暗切換同全螢幕掣（原生 Fullscreen API，唔支援時用 CSS fallback，同 Open Alpha2 一致）。
- FK 由 `servo_map.yaml` 計（offset，逐粒關節同 MuJoCo 對過，誤差 < 1e-13 mm）；`.ubx` 播放跟官方 Alpha2Services 1.1.7.3 流程（leaf 鏈＋block gate＋Loop＋跳 track＋跨 track 續接），202 招逐格（角度／時間／歌）對過全中。
- 無後端、無 build：`web/` 下面靜態檔（three.js r147 已收歸 `web/vendor/`，唔經 CDN）。本地有網用喺 repo root 起 `python -m http.server`；完全離線就咁開 html 再揀模型資料夾。

## RL policy（rl/，GitHub Actions `train-rl`）

- **所有 task 用同一個觀測值格式**（74 個 float）：關節位置 - 預設（20）、上一個 action（20）、機身座標重力（3）、速度指令 vx/vy/wz（3）、phase（2）、目標 - 預設（20；冇 ref 嘅 task 全 0）、加速度計原始讀數（3）同上一步（3）。匯出嘅 `policy.onnx` 有兩個輸出：`action`（回饋入 obs）同 `delta`（＝scale × action，rad）；player 對所有 task 都用 `ctrl = q_default + obs[48:68] + delta`。細節睇 `rl/alpha2_env.py` 開頭。舊 policy（obs 43／65／68，20／100 ms）仍然載入到；新 policy 嘅控制週期由 `meta.ctrl_dt` 決定（5–50 Hz）。
- **預設姿勢＝零位**（所有關節 0：企直、手垂低、腳伸直），唔係 q_init 姿勢：`stand`／`walk` 嘅重置、訓練、抗撞推同評估都圍住零位（obs[0:20] 就係原始關節角；`rl/evaluate.py` 抗撞測試由零位開始）。Zero-action baseline 頂到 8 N 推（傾斜 0.1°），16 N 會跌。
- **被推時踏步**（`stand`，同指令 0 嘅 `walk`）：被推後 1.5 秒內放寬 pose／速度懲罰並獎勵單腳支撐（`w_step`）；其餘時間原地踏步會輕微扣分。預設推力 6 N × 0.1 秒。`rl/evaluate.py` 而家每個推力都會報：機身最終同被推位置相差幾遠（`push.disp`，m）同幾多個控制步（0.1 秒）有腳離地（`push.stepped`）。
- **`web/policy.html`**：獨立嘅 ONNX policy 頁（唔使 ubx-player.html）：GitHub Actions 訓練面板（同一個 `rl-cloud.js`）、載入 policy、用 MuJoCo WASM 試行（`web/policy-sim.js` 直接用 MuJoCo model 畫機械人），有速度 slider／鍵盤、推同重置。只支援新格式（obs 74／68；控制週期跟 `meta.ctrl_dt`，5–50 Hz）。要用 http(s) 開（GitHub Pages 或本機 server）。測試：`python rl/e2e_ref.py policy.onnx /tmp/e2e.json && node web/tools/test-policy-e2e.mjs policy.onnx /tmp/e2e.json`（node 入面用真 MuJoCo WASM＋ONNX 對 Python env）同 `node web/tools/test-policy.mjs /tmp/parity.json policy-sim.js`。
- **控制週期預設 200 ms**（`CTRL_DT`，100 個 2 ms 物理步；0–40 ms 動作延遲＋每步 jitter）。`train-rl` 同 web panel 嘅 `ctrl_dt` 可以揀 0.1／0.05／0.02 秒（10／20／50 Hz，動作更順；真機 <200 ms 要 `fast=true`，實驗性）。50 Hz 嘅 ref 按控制週期內插。`push_steps` 單位仍然係 0.02 秒。
- **Task**：`stand`、`walk`（速度指令：前／後／左／右／轉身，每 4 秒換指令，15% 企定、15% 原地轉；參考 Rhoban/mjlab_microban；冇 ref，phase 用官方前行 loop 嘅 3.8 秒自由運行時鐘；預設範圍 `cmd_vx/vy/wz` ＝ 0.03 m/s、0.02 m/s、0.3 rad/s）、`walk_ref`（原本模仿官方前行）、`getup_back`、`getup_front`。
- Player：載入速度 policy 後出現「速度」一行（vx／vy／wz slider；鍵盤 W/S、A/D、Q/E，空白＝停）。
- 測試：`python rl/test_env.py`、`rl/test_getup.py`、`rl/test_autoloop.py`、`rl/test_delete_policy.py`、`rl/test_ctrl_dt.py`（非預設控制週期）；JS 對 Python：`python rl/dump_parity.py /tmp/parity.json && node web/tools/test-policy.mjs /tmp/parity.json`。
- 注意：200 ms 步長令每 CPU 小時嘅樣本數大約得返舊 20 ms 嘅 1/10；`walk`（速度任務）比 `walk_ref`（跟官方步態）難學好多，想要穩定前行優先用 `walk_ref`。想要最順嘅動作（似 2026-11 初嘅 20 ms policy）就用 `ctrl_dt=0.02`；真機安全優先就保持 0.2。
- **autoloop 評分**：`upright` 用絕對 10°（zero-action baseline 企得太直，用佢做參考會令所有行路 policy 喺 upright 得 0 分）；`walk` 距離佔 0.3，`stand` 用 push 0.6＋upright 0.4；target 按 task（walk 0.80、walk_ref 0.75、stand 0.90、getup 0.90）。`walk` 仲可以俾 autoloop 調 `cmd_vx/vy/wz`：行得唔夠遠會自動降速，行得好先加速。

## 授權
GPL-3.0-only（見 `LICENSE`；`package.xml` license 欄）。覆蓋呢度生出嚟嘅檔（URDF、SRDF、config、launch、本包 script）。mesh 幾何嚟自 maintainer 提供嘅 UBTECH Alpha 2 PC 軟件模型／散件，本包唔授予該第三方素材任何權利。

## 關節限位取捨（另見 config/servo_envelope.yaml 同穩定性一節）
限位死守實測舵機行程（SERVO_CALIBRATION）＋Offset，刻意唔放寬。202 個官方 `.ubx` 動作（95 個檔）約一成格會超標，最多 15 度，主要係膊頭 roll（2／5 號）；掐住呢個限位播嘅 controller 嗰啲格會播細少少。

## 碰撞模型已知限制
- 源模型隻腳 81.5 mm 闊、中心先隔 ~78 mm，兩條 ankle_roll link 喺模型入面本身就疊咗幾 mm（部份位姿會報腳撞腳，關節限位內最多入 ~7 mm）。
- CoACD 預處理將碰撞件某啲位脹大咗幾 mm（箍死喺外觀包圍盒，唔係貼住表面）。

## MuJoCo
- `urdf/alpha2_mujoco.urdf`：物理用複本（淨碰撞件，無外觀、無 frame link、無 base_footprint、MuJoCo `<compiler>` hint）。`mujoco/stand_test.py`：free base＋地下＋位置舵機（kp 20、kv 0.5、逐粒扭力上限 0.785／1.961 N*m）＋關節 armature 0.005 kg*m^2＋implicitfast integrator；要 `pip install mujoco`。
- Armature 同 implicitfast 缺一不可：最輕條 link 主慣量得 ~8e-7 kg*m^2，MuJoCo 預設 explicit 積分喺舵機剛度下數值唔穩（唔加會跌／爆開）。
- 結果（MuJoCo 3.15）：URDF 關節範圍／軸／原點同獨立 FK 對到 0.00000 mm；總質量 2.300 kg；預設企姿企得穩 5 秒（~0.5 度傾）；202 個官方動作開 position servo 重播：193 個企到，9 個跌（無平衡控制器下嘅地板／單腳動作）；mu = 1.0 嗰陣髖 roll 好似 ~30 個動作到 stall（15–37 N*m demand）：係摩擦假象（腳咬死地下、髖照指令側移）。mu = 0.5 嗰陣企得穩嗰 193 個入面得 1 個超髖 roll 死點扭力（BackStand 4.2 N*m）；其餘超 stall 係膊頭 roll（12–14 個）同頭上下（10 個），部份嚟自超校準限位嘅格，可能加自撞。

## MuJoCo WASM（網頁播放器）

- 「物理」模式預設開（開頁自動載入 MuJoCo；頂部「物理」掣可切返純運動學）：播放器嘅 pose（.ubx 播放、slider、IK 點）變成同 `mujoco/stand_test.py` 一樣物理模型嘅位置舵機目標，由官方 `@mujoco/mujoco` 3.17.0 WASM（`web/vendor/mujoco/`，Apache-2.0）喺瀏覽器行；visual mesh 跟 MuJoCo body 擺位，所以會企穩／打滑／跌。掣：重置、摩擦 μ（全部 geom 一齊設）、「行程 +15°」；狀態列＝模擬時間、機身高度、傾角、扭力飽和舵機數、已跌倒（z < 0.15 m 或傾角 > 40°）。
- 模型 `mujoco/alpha2.xml` 由 `python mujoco/make_mjcf.py` 生成（160 件碰撞 STL 內嵌，冇其他檔；`--check` 同 `stand_test.py` 模型對數）。`node mujoco/test_wasm.mjs` 用 WASM 跑 5 秒站立測試（質量／機身高度／傾角同 Python 一樣）。
- 離線（`file://`）：喺播放器揀成個 `alpha2_description` 資料夾，WASM、glue、模型都由資料夾讀。
- 注意：物理跟動作時間行（每個顯示幀推進一次，速度 slider 有效）；時間軸暫停＝物理凍結；拖軸／seek 由該時間嘅 pose 重新開始；FrontStand／BackStand 由企姿開始（唔係瞓低）；骨盆綠點同「錨定」喺此模式冇作用；IK 手／腳點係舵機目標。
- 播放器載入 RL policy：物理模式下揀 `rl/train.py` 匯出嘅 `policy.onnx`（「RL policy」檔案格），撳「▶ 開始」就由 policy 控機器人（再撳變「■ 停止」）（obs 43 → action 20，50 Hz，常數同 `rl/alpha2_env.py` 一致）；「推」＝推機身一下。用 onnxruntime-web 1.31.1（`web/vendor/ort/`，MIT，約 15 MB，用到先載入）；JS 推論同 Python env 對得上（obs 一樣、action 差約 1e-7）。離線 `file://` 要先揀成個資料夾。
- 走路 policy：`rl/train.py --task walk`（或 train-rl workflow 揀 task=walk）模仿官方前進動作（`rl/ref/forward.json`，由 `node rl/make_ref.mjs actions/1508999860568.ubx rl/ref/forward.json 300 490` 生成；第 300 至 490 幀完全重複，所以步態可以循環）。policy 輸出 reference 附近嘅殘差（obs 65）。`rl/pretrained/walk_forward.onnx` 係單核 16 分鐘煙霧訓練結果：10/10 評估 episode（有隨機化同推撞）企足 20 秒，前進約 0.24 m，開環 reference 係 0.27 m，即係企得穩但未贏過 reference；想更強要喺 Actions 跑長啲。喺播放器「RL policy」格揀（online 會自動攞 reference；離線揀成個資料夾，或者將 `ref.json` 同 .onnx 一齊揀）。
- MuJoCo 接觸摩擦取兩個 geom 較大者。`stand_test.py` 只將地面設 0.5，機身 geom 仍係預設 1.0，所以實際腳底 μ＝1.0；播放器係全部 geom 一齊設。

## Isaac Sim
無跑過（build 環境無 GPU）。`urdf/alpha2_isaac.urdf`（相對 mesh 路徑）、`isaac/import_and_stand.py` 同 `isaac/README.md` 備好；offline pre-flight check 過咗（見 isaac/README.md）。

## Gazebo
- 淨係用 libsdformat 14 試過（由 source 起嘅 Gazebo Harmonic parser），無真係模擬過（build 環境無 Gazebo runtime／GPU）。
- `urdf/alpha2.urdf` 零 error／warning load 到：23 links、22 joints（20 revolute）、總質量 2.30002 kg、慣量全部合法、160 個碰撞、關節限位／effort／damping 照跟。
- Gazebo 掉冇質量 link，所以 `camera_link` 同 `accel_link`（sensor 座）帶住 10 mg 象徵慣量、用 `<gazebo reference=... preserveFixedJoint>` 留低；其餘 frame（腳底、手尖、相機光學）變 SDF `<frame>`。腳摩擦 mu1／mu2 = 1.0（兩邊 ankle_roll）。
- `model.sdf`＋`model.config`（sdformat 生；mesh URI `model://alpha2_description/...`，181 個全解到）同 `gazebo/alpha2_world.sdf`（DART、地下、經 `<include>` 入模、20 個 JointPositionController plugin：kp 20、kv 0.5、扭力上限 = 舵機死點扭力）。用法：`export GZ_SIM_RESOURCE_PATH=<alpha2_description 上層>; gz sim -r gazebo/alpha2_world.sdf`。
- Controller gain 照 MuJoCo 試出嚟嗰套；Gazebo 無 joint armature，啲超輕 link 可能令舵機震——咁就調低 kp／kd 或 step。
- Gazebo Classic 直接食 URDF（生出嚟嘅 SDF 係 1.11 版）。

## 摩擦（模擬用）
腳／地下摩擦定咗 mu = 0.5（Gazebo ankle mu1／mu2 同地下、MuJoCo stand_test 嘅 FRICTION），係 202 動作實測後定嘅：mu = 1.0 嗰陣髖 roll 要 15–37 N*m，mu = 0.5 跌返 ~1–4 N*m。真實地板／腳摩擦未知；量過（例如斜面試）請改。

## 同公開規格對照
- 公開（零售 listing 引嘅 UBTECH 規格）：高 438 x 闊 218 x 深 122 mm；press／CNET 話 ~5 磅（約 2.27 kg）；Hello Alpha 說明書影到約 2.4 kg（OCR，部份亂碼）。模型：高 437 mm；闊 205 mm（零位、手垂低）；深 128 mm（= 腳長）；質量 2.3 kg（maintainer 講）。
- 舵機扭力：說明書寫 20 kg*cm 同 8 kg*cm；Alpha 1S UBT-12HC 舵機（42 g、44 x 22.5 x 29 mm）標 8 kg*cm @ 6.5 V、12 kg*cm @ 8.5 V。URDF 用 maintainer 嘅死點扭力：輕舵機 8 kg*cm（0.785 N*m，maintainer 更正過，本來寫 12 kg*cm）、重舵機 20 kg*cm（1.961 N*m）。

## 202 個官方動作穩定性（MuJoCo，mu 0.5，開環位置舵機，扭力上限 8／20 kg*cm）
真機 ground truth（maintainer）：FrontStand 同 stretch forward 以外，部部真機播都唔跌。
- 素 setup（URDF／校準關節限位、每格 = move s tick 再 hold e tick）播完有 5 個真機播到嘅動作模型瞓低：body being hollowed out、Sirius、london bridge is falling down（檔 1466392694013），加真係會跌嘅 FrontStand 同 stretch forward。
- 起因：
  * body being hollowed out：指令舵機值（ID9 = 25、ID14 = 215、ID5 = 25）出咗實測 SERVO_CALIBRATION（[35,230]、[10,205]、[30,190]）；掐住行唔到個深蹲，模型向前仆落腳趾。放寬 15 度搞掂。即係實測行程緊過真舵機喺官方動作郁到嘅範圍（config/servo_envelope.yaml 列咗 202 招實際用嘅範圍；URDF 限位刻意唔放寬）。
  * Sirius：move-then-hold 時序會跌，成個（s+e）slot smooth 插值就企到。
  * 唔關事（驗過）：扭力上限（無限／兩倍扭力一樣跌）、舵機速（全部指令速 ≤ 5.4 rad/s）、自撞幾何、摩擦（0.3–1.5）、電／板質量。
- 最貼真機設定：全 slot smooth 插值＋關節範圍放寬 15 度：淨 FrontStand、stretch forward 同一個 london bridge 檔瞓低（202 中 199 同真機一致）。
- 未解：london bridge is falling down（檔 1466392694013，27 秒）：~19.5 秒起模型單左腳企（右腳提起）、身向左拗 50–70 度、COM 喺腳左面 ~11–16 cm，23.8 秒跌；摩擦、時序、限位都改變唔到。真機嗰段做乜未知（係咪用左手／手肘掂地？）。
- 由接觸點計嘅 COM／ZMP-margin 統計唔可靠（槍槍都 flag），唔採信。跌唔跌睇終態（base 高 < 0.15 m 或傾 > 40 度），唔睇身傾（鞠躬、挨身 legit 會過 45 度）。

## 網頁工具（本 repo 新增，非原英文檔所有）
- `web/ubx-player.html` — 純靜態 UBX 播放器：即場 parse `.ubx`，21 件原裝 mesh（three.js，已 vendor）＋配樂同步播（voice 幀獨立 clock，起新歌打斷舊歌，`playbackRate` 跟速度）；腳部錨定、質心標記、數據驅動世界位移（腳鎖）、FrontStand／BackStand 瞓低起身、IK 拖手／腳／身體（雙腳釘地、鞠躬／重心轉移）、手機／平板版面。FK 參數由 URDF＋servo_map.yaml 機器生成（`web/fk-params.js`），解析同 openalpha2 嘅 `ubx_to_traj.py` 逐 byte 對過；成套 FK 同 MuJoCo 對過（21 條 link 誤差 < 1e-13 mm）。開法：repo root 起 `python -m http.server`，完全離線就咁開 html 再揀成個模型資料夾；或經 GitHub Pages（`.github/workflows/static.yml`，Settings → Pages → Source 揀 GitHub Actions）。
- `actions/` — 隨包附送 202 招官方 `.ubx`（`manifest.json` 清單、`names.json` 中英文名、`actionInfo.txt` 原檔；mp3 配樂同目錄，播片嗰陣先落）。授權同 mesh 一樣：UBTECH 原廠素材，本包唔授予任何權利。
- `web/tools/` — `extract_fk_params.py`（抽 FK 參數）、`make_test_ubx.py`（最小合法 `.ubx` 回歸測試）、`make_manifest.py`（生 `actions/manifest.json`）。
