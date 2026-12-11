// rl-cloud.js - "GitHub 雲端訓練" panel for ubx-player.html (GPL-3.0-only, same as the package).
// Sets the training options in the page, starts .github/workflows/train.yml through the GitHub REST API
// (workflow_dispatch), follows the run, then loads the finished policy from the `policies` branch
// (raw.githubusercontent.com/<repo>/policies/<task>/<name>/{policy.onnx,ref.json,meta.json,curve.json}, listed in policies/index.json)
// into the existing RL-policy loader (MJSIM.loadPolicy). Every named policy is kept; the panel lists, compares and plots them.
// The training itself runs on GitHub Actions (CPU); this page never runs it.
// Token: a fine-grained personal access token for THIS repo only, permission "Actions: Read and write". It is typed in
// the page, kept in memory (or localStorage if "remember" is ticked) and sent only to api.github.com. Never put it in the html.
// Deleting a policy dispatches delete-policy.yml (the workflow has its own contents: write GITHUB_TOKEN), so the token
// still only needs Actions: Read and write.
// Reading status / results of a public repo needs no token (60 API requests per hour per IP without one).
(function () {
  'use strict';
  var API = 'https://api.github.com', LSK = 'rlcloud.v1';
  // PARAMS_VER: bump when a default in PARAMS changes.  The panel used to save EVERY field, so a browser that had saved the old default (w_res 0.05) kept sending it as a "changed" value after the
  // default became 0.02 (seen in meta.json of walk_lib-20261210-2043).  Now only values that differ from the default are saved, and saved values of an older PARAMS_VER are dropped.
  var PARAMS_VER = 3;
  var PARAMS = [   // keys / ranges must equal _DEF / _LIM in rl/alpha2_env.py (values are clamped there as well); t = tasks it applies to (none = all), g = group in the panel
    { k: 'push_force', def: 6, min: 0, max: 80, step: 0.5, g: 'push' },
    { k: 'push_steps', def: 5, min: 1, max: 25, step: 1, g: 'push' },
    { k: 'push_prob', def: 0.7, min: 0, max: 1, step: 0.05, g: 'push' },
    { k: 'w_tilt', def: 2, min: 0, max: 10, step: 0.5, g: 'rew' },
    { k: 'w_pose', def: 0.1, min: 0, max: 2, step: 0.05, g: 'rew', t: ['stand', 'walk_lib'] },
    { k: 'w_track', def: 1, min: 0, max: 5, step: 0.1, g: 'rew', t: ['walk_ref', 'walk_lib', 'getup_back', 'getup_front'] },
    { k: 'w_up', def: 0.5, min: 0, max: 5, step: 0.1, g: 'rew', t: ['getup_back', 'getup_front'] },
    { k: 'w_stand', def: 1, min: 0, max: 10, step: 0.5, g: 'rew', t: ['getup_back', 'getup_front'] },
    { k: 'w_smooth', def: 0.02, min: 0, max: 1, step: 0.01, g: 'rew' },
    { k: 'w_torque', def: 0.002, min: 0, max: 0.05, step: 0.001, g: 'rew' },
    { k: 'w_air', def: 0.5, min: 0, max: 3, step: 0.1, g: 'rew', t: [] },
    { k: 'w_res', def: 0.02, min: 0, max: 1, step: 0.01, g: 'rew', t: ['walk_lib', 'walk_ref'] },
    { k: 'w_vel', def: 2, min: 0, max: 5, step: 0.1, g: 'rew', t: ['walk_lib'] },
    { k: 'w_cap', def: 1, min: 0, max: 5, step: 0.1, g: 'rew', t: ['walk_lib'] },
    { k: 'w_alt', def: 0.3, min: 0, max: 3, step: 0.1, g: 'rew', t: ['walk_lib'] },
    { k: 'w_step', def: 0.5, min: 0, max: 3, step: 0.1, g: 'rew', t: ['stand', 'walk_lib'] },
    { k: 'cmd_vx', def: 0.03, min: 0, max: 0.3, step: 0.01, g: 'cmd', t: [] },
    { k: 'cmd_vy', def: 0.02, min: 0, max: 0.2, step: 0.01, g: 'cmd', t: [] },
    { k: 'cmd_wz', def: 0.3, min: 0, max: 2, step: 0.05, g: 'cmd', t: [] }
  ];
  var TXT = {
    rc_title: ['☁ GitHub 雲端訓練', '☁ GitHub cloud training'],
    rc_intro: ['', ''],
    rc_repo: ['Repo', 'Repo'],
    rc_token: ['Token', 'Token'],
    rc_token_t: ['fine-grained token，只揀呢個 repo，權限 Actions: Read and write（訓練、取消同刪除都係經 workflow）。只會傳去 api.github.com。',
      'fine-grained token, this repo only, permission Actions: Read and write (train, cancel and delete all dispatch a workflow). Sent to api.github.com only.'],
    rc_remember: ['記住', 'remember'],
    rc_remember_t: ['存入呢個瀏覽器嘅 localStorage（公用電腦唔好剔）', 'Store in this browser\'s localStorage (do not tick on a shared computer)'],
    rc_new_token: ['建立 token ↗', 'Create token ↗'],
    rc_task: ['任務', 'Task'],
    rc_stand: ['站穩抗推', 'Stand / balance'],
    rc_walk: ['步行（速度指令：前後左右＋轉身）', 'Walk (velocity command: forward / back / left / right / turn)'],
    rc_walk_ref: ['步行（模仿官方前行）', 'Walk (imitate official forward walk)'],
    rc_walk_lib: ['步行（按指令揀官方動作：前進／後退／側移／轉身＋平衡殘差）', 'Walk (command picks an official action: forward / back / side / turn + balance residual)'],
    rc_getup_back: ['起身（仰躺・頭向上，官方 BackStand）', 'Get up (on the back, face up; official BackStand)'],
    rc_getup_front: ['起身（趴著・頭向下，官方 FrontStand）', 'Get up (on the front, face down; official FrontStand)'],
    rc_minutes: ['時長（分鐘）', 'Minutes'],
    rc_minutes_t: ['1–340。GitHub 單個 job 最長 6 小時（連安裝同評估），所以 330（5.5 小時）係安全上限。想試流程可以先用 30。', '1-340. A GitHub job is limited to 6 h including setup and evaluation, so 330 (5.5 h) is the safe maximum. Use 30 to just try the flow.'],
    rc_resume: ['接續上次 checkpoint', 'Resume from the last checkpoint'],
    rc_adv: ['進階（唔識可以唔郁）', 'Advanced (leave as is if unsure)'],
    rc_reset: ['還原預設', 'Reset defaults'],
    rc_seed: ['seed', 'seed'],
    rc_ctrl_dt: ['控制週期', 'Control period'],
    rc_ctrl_dt_t: ['0.2 秒＝5 Hz（真機穩定下限，預設）；0.1／0.05／0.02 秒會更順，但真機要用 fast=true（實驗性），否則 200 ms 跑會 out-of-distribution。', '0.2 s = 5 Hz (real-robot floor, default); 0.1 / 0.05 / 0.02 s are smoother, but the real robot needs fast=true (experimental) or the policy runs out-of-distribution at 200 ms.'],
    p_push_force: ['推力 N', 'Push force N'],
    p_push_force_t: ['隨機推機身嘅力（訓練抗推用）。0＝唔推。', 'Random push on the body during training. 0 = no pushes.'],
    p_push_steps: ['推持續（×0.02 秒）', 'Push length (x 0.02 s)'],
    p_push_steps_t: ['每次推持續幾耐，單位 0.02 秒。1＝20 毫秒；5＝0.1 秒（半個 0.2 秒控制步）。', 'How long a push is held, in units of 0.02 s. 1 = 20 ms; 5 = 0.1 s (half of a 0.2 s control step).'],
    p_push_prob: ['推嘅機率', 'Push probability'],
    p_push_prob_t: ['每 2 秒一次機會，有幾大機率推。', 'Chance of a push at each 2 s slot.'],
    p_w_tilt: ['傾斜懲罰', 'Tilt penalty'],
    p_w_tilt_t: ['越大越努力保持直立。', 'Bigger = tries harder to stay upright.'],
    p_w_pose: ['偏離企姿懲罰（站穩）', 'Pose-deviation penalty (stand)'],
    p_w_pose_t: ['只係「站穩」任務：越大越貼近預設企姿。', '"Stand" only: bigger = stays closer to the default stance.'],
    p_w_track: ['跟隨獎勵（步行）', 'Tracking reward (walk)'],
    p_w_track_t: ['步行任務：越大越貼近速度指令（模仿官方前行：越貼近官方動作）。', 'Walk tasks: bigger = follows the velocity command (reference walk: the official motion) more closely.'],
    p_w_air: ['單腳支撐獎勵', 'Single-support reward'],
    p_w_air_t: ['只係「步行」（速度指令）：有指令時獎勵一隻腳離地，鼓勵真正踏步。', '"Walk" (velocity) only: rewards one foot in the air while a command is active, encouraging real steps.'],
    p_w_step: ['被推踏步獎勵', 'Push-recovery step reward'],
    p_w_step_t: ['站穩（同指令 0 嘅步行）：被推後 1.5 秒內獎勵踏步（一隻腳離地）去穩住；其餘時間罰原地踏步。0＝唔鼓勵踏步。', 'Stand (and walk with a zero command): rewards stepping (one foot in the air) in the 1.5 s after a push to catch the fall; stepping on the spot otherwise is penalised. 0 = no stepping incentive.'],
    p_cmd_vx: ['最大前後速度 m/s', 'Max forward/back speed m/s'],
    p_cmd_vx_t: ['只係「步行」（速度指令）：訓練時 vx 指令範圍 ±，player 嘅 slider 都用呢個範圍。', '"Walk" (velocity) only: training range ± of the vx command; the player sliders use it too.'],
    p_cmd_vy: ['最大左右速度 m/s', 'Max sideways speed m/s'],
    p_cmd_vy_t: ['只係「步行」（速度指令）：vy 指令範圍 ±。', '"Walk" (velocity) only: range ± of the vy command.'],
    p_cmd_wz: ['最大轉身速度 rad/s', 'Max turn rate rad/s'],
    p_cmd_wz_t: ['只係「步行」（速度指令）：wz 指令範圍 ±。', '"Walk" (velocity) only: range ± of the wz command.'],
    p_w_smooth: ['動作平滑懲罰', 'Action-smoothness penalty'],
    p_w_smooth_t: ['越大動作越柔和（少抖動）。', 'Bigger = smoother, less jitter.'],
    p_w_torque: ['扭力懲罰', 'Torque penalty'],
    p_w_torque_t: ['越大越慳力（對舵機較溫和）。', 'Bigger = uses less torque (gentler on the servos).'],
    rc_start: ['▶ 開始訓練', '▶ Start training'],
    rc_stop: ['■ 取消', '■ Cancel run'],
    rc_refresh: ['↻ 狀態', '↻ Status'],
    rc_load: ['⬇ 載入', '⬇ Load'],
    rc_load_t: ['載入揀咗嗰個 policy 到上面嘅 RL policy', 'Load the selected policy into the RL policy box above'],
    rc_del: ['🗑 刪除', '🗑 Delete'],
    rc_del_t: ['永久刪除呢個 policy（由 policies branch 刪走，亦會更新 index.json）', 'Permanently delete this policy from the policies branch (updates index.json too)'],
    rc_del_confirm: ['確定刪除「{name}」？\n\n會由 policies branch 刪走呢個 policy 同 index entry，無法復原。\n（Autoloop 嘅 champion checkpoint 唔會受影響。）',
      'Delete "{name}"?\n\nThis removes the policy and its index entry from the policies branch. This cannot be undone.\n(The autoloop champion checkpoint is not affected.)'],
    rc_del_no_token: ['刪除要 token（Actions: Read and write）', 'Deleting needs a token (Actions: Read and write)'],
    rc_del_started: ['已送出刪除，等 GitHub 排隊…', 'Delete sent, waiting for GitHub to queue it…'],
    rc_del_running: ['刪除中…', 'deleting…'],
    rc_del_ok: ['已刪除，清單已更新', 'Deleted; the list is updated'],
    rc_del_bad: ['刪除失敗：', 'Delete failed: '],
    rc_del_timeout: ['刪除 run 仲未完成，去 Actions 睇下', 'The delete run has not finished; check the Actions tab'],
    rc_name: ['名稱', 'Name'],
    rc_name_t: ['留空＝自動（任務＋時間）。英文、數字、- 同 _，最多 32 字；同任務同名會覆蓋。', 'Empty = automatic (task + time). Letters, digits, - and _, max 32; the same task + name is overwritten.'],
    rc_bad_name: ['名稱只可用英文、數字、- 同 _（最多 32 字），而且唔可以係 legacy', 'Name: letters, digits, - and _ only (max 32), and not "legacy"'],
    rc_list: ['已訓練嘅 policy', 'Trained policies'],
    rc_list_t: ['重新讀取清單', 'Reload the list'],
    rc_empty: ['（未有 policy，先跑一次訓練）', '(no policies yet, run a training first)'],
    rc_pick: ['請先揀一個 policy', 'Pick a policy first'],
    rc_cmp: ['比較／訓練曲線', 'Compare / learning curves'],
    rc_b: ['對比', 'vs'],
    rc_none: ['（無）', '(none)'],
    rc_m_len: ['平均存活步數', 'mean episode length'],
    rc_m_rew: ['平均獎勵', 'mean reward'],
    rc_nocurve: ['呢個 policy 冇訓練曲線（舊版訓練）', 'This policy has no learning curve (older training)'],
    rc_curve_note: ['曲線係訓練期間（加推力、隨機動作）嘅成績，通常低過最後評估。', 'Curve = performance during training (pushes, stochastic actions); usually lower than the final evaluation.'],
    rc_xaxis: ['訓練步數', 'training steps'],
    th_name: ['名稱', 'name'], th_task: ['任務', 'task'], th_min: ['分鐘', 'min'], th_steps: ['步數', 'steps'],
    th_eval: ['評估', 'eval'], th_base: ['基準', 'base'], th_cfg: ['參數（唔同預設）', 'params (non-default)'],
    rc_default: ['預設', 'default'],
    rc_success: ['起身成功率', 'get-up success'],
    rc_show_old: ['顯示舊格式（20 ms）policy', 'Show old-format (20 ms) policies'],
    rc_t_stand: ['站穩', 'Stand'], rc_t_walk: ['步行·速度指令', 'Walk·velocity'], rc_t_walk_ref: ['步行·模仿', 'Walk·reference'], rc_t_walk_lib: ['步行·動作庫', 'Walk·library'], rc_t_getup_back: ['起身·仰躺', 'Get-up·back'], rc_t_getup_front: ['起身·趴著', 'Get-up·front'],
    rc_loop_w: ['loop', 'loop'], rc_gen_w: ['第', 'gen'], rc_fmt_new: ['新格式 5–50 Hz', 'new 5–50 Hz'], rc_fmt_old: ['舊格式 20ms', 'old 20ms'],
    rc_score: ['評分', 'score'],
    th_score: ['評分', 'score'], th_gen: ['世代', 'gen'], th_push: ['抗推', 'push'], th_tilt: ['傾斜°', 'tilt°'], th_x: ['距離m', 'x m'], th_ok: ['採用', 'kept'],
    rc_loop: ['♻ 自動循環（訓練→評估→調整→再訓練）', '♻ Auto loop (train → evaluate → adjust → train again)'],
    rc_loop_task_hint: ['（跟「訓練」頁揀嘅任務同 seed）', '(follows the task and seed chosen on the Train tab)'],
    rc_loop_intro: ['每個世代並行訓練幾個候選，用嚴格評估（傾斜、距離、抗推）評分；最好嗰個如果明顯贏過現任 champion 就取代佢，然後自動調整推力／reward 權重再開下一世代，直至達標、冇進步或到上限。任務同 seed 用上面嘅設定。已存在嘅 loop 會由佢嘅狀態繼續（其餘設定唔會改）。',
      'Each generation trains several candidates in parallel and scores them with the strict evaluation (tilt, distance, push survival). The best one replaces the champion only if it is clearly better; the push / reward settings are then adjusted and the next generation starts by itself until the target is reached, nothing improves or the limit is hit. Task and seed come from the settings above. An existing loop continues from its state (other settings are not changed).'],
    rc_loop_id: ['Loop 名稱', 'Loop name'], rc_loop_k: ['候選數／世代', 'Candidates / gen'], rc_loop_min: ['分鐘／候選', 'Minutes / candidate'],
    rc_loop_gens: ['最多世代', 'Max generations'], rc_loop_pat: ['耐性（世代）', 'Patience (gens)'],
    rc_loop_start: ['▶ 開始／繼續循環', '▶ Start / continue loop'], rc_loop_stop: ['■ 停止循環', '■ Stop loop'], rc_loop_refresh: ['↻ 循環狀態', '↻ Loop status'],
    rc_loop_stop_t: ['取消正在運行／排隊嘅 autoloop run（進行中嗰個世代會作廢）', 'Cancels the running / queued autoloop runs (the generation in progress is lost)'],
    rc_bad_loop: ['Loop 名稱只可用英文、數字、- 同 _（最多 20 字）', 'Loop name: letters, digits, - and _ only (max 20)'],
    rc_loop_started: ['已送出 autoloop，等 GitHub 排隊…（頭一個世代會做 baseline 評估，所以較耐）', 'autoloop dispatched, waiting for GitHub to queue it… (the first generation also evaluates the baseline, so it takes longer)'],
    rc_loop_restarting: ['Loop 已停止，用重啟模式繼續（再跑「最多世代」個世代）：', 'The loop was stopped; resuming it in restart mode ("Max generations" more generations): '],
    rc_loop_restart_hint: [' · 撳「開始／繼續循環」會重啟', ' · press Start / continue to restart it'],
    rc_loop_none: ['未有呢個 loop 嘅狀態（未開始，或者第一個世代未完）', 'No state for this loop yet (not started, or the first generation has not finished)'],
    rc_loop_stopped_n: ['已取消 run 數目：', 'Runs cancelled: '],
    rc_loop_running: ['進行中', 'running'], rc_loop_idle: ['未見運行中嘅 run（可能已被取消）', 'no run in progress (maybe cancelled)'],
    rc_loop_gen: ['世代', 'generation'], rc_loop_champ: ['champion', 'champion'], rc_loop_pat_s: ['耐性', 'patience'],
    rc_run: ['查看 run ↗', 'View run ↗'],
    rc_no_repo: ['請輸入 repo（owner/名）', 'Enter the repo as owner/name'],
    rc_no_token: ['要先貼 token 先可以開始訓練或刪除 policy（只睇狀態同載入結果就唔使）', 'A token is needed to start training or delete a policy (not needed to just view status or load results)'],
    rc_started: ['已送出，等 GitHub 排隊…', 'Sent, waiting for GitHub to queue it…'],
    rc_queued: ['排隊中', 'queued'],
    rc_running: ['訓練中', 'running'],
    rc_done_ok: ['完成 ✔', 'finished ✔'],
    rc_done_bad: ['結束但失敗／取消：', 'ended without success: '],
    rc_elapsed: ['已用', 'elapsed'],
    rc_no_run: ['未見到新 run，稍後再撳「狀態」', 'No new run yet, press Status again shortly'],
    rc_cancelled: ['已要求取消', 'Cancel requested'],
    rc_loading: ['載入中…', 'Loading…'],
    rc_loaded: ['已載入', 'Loaded'],
    rc_eval: ['評估平均存活', 'eval mean survival'],
    rc_steps: ['步', 'steps'],
    rc_e401: ['Token 無效或已過期', 'Token invalid or expired'],
    rc_e403: ['Token 冇權限：要 Actions: Read and write，同埋揀咗呢個 repo', 'Token lacks permission: needs Actions: Read and write on this repo'],
    rc_e404: ['搵唔到 workflow／repo（repo 名錯，或者 token 冇揀呢個 repo，或者 train.yml／delete-policy.yml 未 push）', 'Workflow/repo not found (wrong repo name, token not scoped to this repo, or train.yml / delete-policy.yml not pushed yet)'],
    rc_e422: ['GitHub 拒絕參數（422）：train.yml 可能語法錯、未 push，或者冇 workflow_dispatch（詳情見括號）', 'GitHub rejected the request (422): train.yml may have a YAML error, may not be pushed, or may lack workflow_dispatch (see the message in brackets)'],
    rc_tab_train: ["訓練", "Train"],
    rc_tab_pol: ["Policy", "Policies"],
    rc_tab_loop: ["自動循環", "Auto loop"],
    rc_conn_edit: ["⚙ 設定", "⚙ Setup"],
    rc_conn_check: ["檢查連線", "Check connection"],
    rc_conn_checking: ["檢查緊…", "checking…"],
    rc_conn_ro: ["唯讀（未有 token：可睇結果／載入，唔可以開始訓練／刪除）", "read-only (no token: can view / load results, cannot start training / delete)"],
    rc_conn_ok: ["已連接 · token 有效", "connected · token valid"],
    rc_conn_bad: ["連線有問題（repo 名或 token）", "connection problem (repo name or token)"],
    rc_token_hint: ["Token 只用嚟叫 GitHub Actions 開工、取消同刪除 policy；只送去 api.github.com，唔會寫入 html。", "The token is only used to start / cancel GitHub Actions runs and delete policies; it is sent to api.github.com only and never written into the html."],
    rc_ts_stand: ["站穩", "Stand"],
    rc_th_stand: ["被推唔跌，會踏步穩住", "Resists pushes, steps to recover"],
    rc_ts_walk: ["步行", "Walk"],
    rc_th_walk: ["前後左右＋轉身指令", "Fwd / back / side / turn commands"],
    rc_ts_walk_ref: ["模仿步行", "Imitate walk"],
    rc_th_walk_ref: ["跟官方前行動作", "Follows the official forward walk"],
    rc_ts_walk_lib: ["動作庫步行", "Library walk"],
    rc_th_walk_lib: ["前後左右＋轉身指令揀官方動作，策略只補平衡", "Command picks the official action; the policy only adds balance"],
    rc_ts_getup_back: ["仰躺起身", "Get up (back)"],
    rc_th_getup_back: ["仰躺爬起企好（BackStand）", "From lying on the back (BackStand)"],
    rc_ts_getup_front: ["趴著起身", "Get up (front)"],
    rc_th_getup_front: ["趴低爬起企好（FrontStand）", "From lying face down (FrontStand)"],
    rc_pre_test: ["⚡ 30分 試跑", "⚡ 30 min test"],
    rc_pre_mid: ["2 小時", "2 h"],
    rc_pre_full: ["5.5 小時 最長", "5.5 h max"],
    rc_eta: ["預計完成", "ETA"],
    rc_left: ["約剩", "about"],
    rc_changed: ["項已改", "changed"],
    rc_g_push: ["推力（抗干擾）", "Pushes (robustness)"],
    rc_g_rew: ["獎勵權重", "Reward weights"],
    rc_g_cmd: ["速度指令範圍", "Command range"],
    p_w_up: ["起身進度獎勵", "Get-up progress reward"],
    p_w_up_t: ["只係起身任務：越大越鼓勵身體抬高／向直立進展。", "Get-up only: bigger = rewards raising the body / progress towards upright."],
    p_w_stand: ["企穩獎勵", "Standing reward"],
    p_w_stand_t: ["只係起身任務：成功企起之後每步嘅獎勵。", "Get-up only: reward per step once the robot is standing."],
    rc_auto: ["完成後自動載入，並跳去 Policy", "When done: load it and jump to Policies"],
    rc_done_ready: ["訓練完成，已加入 Policy 清單", "Training finished, added to the policy list"],
    rc_load_latest: ["⚡ 載入最新", "⚡ Load newest"],
    rc_all: ["全部", "All"],
    rc_no_match: ["呢個分類未有 policy", "No policies in this category"],
    rc_hidden_old: ["已隱藏舊格式 policy：", "Hidden old-format policies: "],
    rc_list_hint: ["撳一下揀、連撳兩下載入；卡右邊 ⇄ 設為曲線對比，🗑 刪除。", "Click to select, double-click to load; ⇄ on a card sets it as the comparison curve, 🗑 deletes it."],
    rc_cmp_t: ["同揀咗嗰個對比曲線", "Compare the curve with the selected one"],
    rc_fmt_old2: ["舊", "old"],
    rc_ehttp: ['GitHub 回應錯誤', 'GitHub error']
  };
  function addI18n() { if (typeof I18N === 'undefined') return; Object.keys(TXT).forEach(function (k) { I18N[k] = { zh: TXT[k][0], en: TXT[k][1] }; }); }
  function tt(k) { return typeof T === 'function' ? T(k) : (TXT[k] ? TXT[k][0] : k); }
  function $(id) { return document.getElementById(id); }

  // ---- state (persisted in localStorage when available) ----
  var ST = { repo: '', token: '', remember: false, tab: 'train', auto: true, min0: 0, task: 'walk_lib', name: '', minutes: 330, resume: true, seed: 0, ctrl_dt: '0.2', params: {}, runId: 0, t0: 0, task0: 'walk_lib' };
  var TASKS = ['stand', 'walk_ref', 'walk_lib', 'getup_back', 'getup_front'];   // what can be TRAINED; the velocity walk from scratch ('walk') was removed (policies of it are still listed / playable / deletable)
  function taskOf(t) { return TASKS.indexOf(t) >= 0 ? t : 'walk_lib'; }
  var LOOP = { id: '', k: 3, min: 330, gens: 10, pat: 3 }, loopTimer = 0, loopChamp = '', IDX = [], CURVES = {}, chartTok = 0, NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$/, PATH_RE = /^(stand|walk|walk_ref|walk_lib|getup_back|getup_front)(\/[A-Za-z0-9_-]{1,32})?$/;
  var timer = 0, branchCache = {}, busy = false;
  var DELETED = {};   // path -> time: hides a just-deleted policy while raw.githubusercontent.com catches up
  var deleteJobs = {};   // path -> { t0, attempts, timer, dispatching }: each delete is followed independently
  function lsGet() { try { return JSON.parse(localStorage.getItem(LSK) || '{}'); } catch (e) { return {}; } }
  function lsSet() {
    try {
      var o = { pv: PARAMS_VER, repo: ST.repo, remember: ST.remember, tab: ST.tab, auto: ST.auto, min0: ST.min0, task: ST.task, name: ST.name, loop: LOOP, minutes: ST.minutes, resume: ST.resume, seed: ST.seed, ctrl_dt: ST.ctrl_dt, params: ST.params, runId: ST.runId, t0: ST.t0, task0: ST.task0 };
      if (ST.remember) o.token = ST.token;
      localStorage.setItem(LSK, JSON.stringify(o));
    } catch (e) { /* storage unavailable: keep working in memory */ }
  }
  function guessRepo() {
    var m = /^([^.]+)\.github\.io$/.exec(location.hostname);
    if (m) { var p = location.pathname.split('/').filter(Boolean)[0]; if (p) return m[1] + '/' + p; }
    return 'arthurson/ubtech-alpha2-urdf';
  }

  // ---- pure helpers (also used by the tests) ----
  function clampNum(v, lo, hi, d) { v = parseFloat(v); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; }
  function buildInputs(s) {   // -> workflow_dispatch `inputs` (all strings); cfg only carries values that differ from the defaults
    var cfg = {};
    PARAMS.forEach(function (p) {
      var v = s.params && s.params[p.k]; if (v === undefined || v === null || v === '') return;
      v = clampNum(v, p.min, p.max, p.def); if (Math.abs(v - p.def) > 1e-12) cfg[p.k] = v;
    });
    var dt = String(s.ctrl_dt || '0.2'); if (['0.2', '0.1', '0.05', '0.02'].indexOf(dt) < 0) dt = '0.2';
    return {
      task: taskOf(s.task),
      ctrl_dt: dt,
      minutes: String(Math.round(clampNum(s.minutes, 1, 340, 60))),
      resume: s.resume ? 'true' : 'false',
      seed: String(Math.max(0, Math.round(clampNum(s.seed, 0, 1e9, 0)))),
      cfg: JSON.stringify(cfg),
      name: String(s.name || '').trim()
    };
  }
  function fmtDur(ms) { var s = Math.max(0, Math.round(ms / 1000)), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return (h ? h + 'h ' : '') + m + 'm'; }

  // ---- GitHub API ----
  async function gh(path, opt) {
    opt = opt || {};
    var h = { 'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28' };
    if (ST.token) h.Authorization = 'Bearer ' + ST.token;
    if (opt.body) h['Content-Type'] = 'application/json';
    var r = await fetch(API + path, { method: opt.method || 'GET', headers: h, body: opt.body ? JSON.stringify(opt.body) : undefined });
    if (r.ok) return r;
    var msg = '', k = r.status === 401 ? 'rc_e401' : r.status === 403 ? 'rc_e403' : r.status === 404 ? 'rc_e404' : r.status === 422 ? 'rc_e422' : null;
    try { var j = await r.json(); msg = j && j.message ? j.message : ''; } catch (e) { /* no body */ }
    var e = new Error((k ? tt(k) : tt('rc_ehttp') + ' ' + r.status) + (msg ? ' (' + msg + ')' : '')); e.status = r.status; throw e;
  }
  async function defaultBranch(repo) {
    if (branchCache[repo]) return branchCache[repo];
    var j = await (await gh('/repos/' + repo)).json(); return (branchCache[repo] = j.default_branch || 'main');
  }

  // ---- UI ----
  var TASK_ORDER_UI = ['walk_lib', 'stand', 'walk_ref', 'getup_back', 'getup_front'];
  var TASK_ICON = { stand: '🧍', walk: '🚶', walk_ref: '👣', walk_lib: '🧭', getup_back: '🛌', getup_front: '🤸' };
  var PRESETS = [[30, 'rc_pre_test'], [120, 'rc_pre_mid'], [330, 'rc_pre_full']];
  var FLT = '';   // policy list filter (task or '')
  var CSS = [
    '#rlcBox{--ln:var(--line,var(--panel-bd,#c9c9d3));--ac:var(--accent,#2563eb);--mu:var(--mute,var(--muted,#777));--sf:rgba(128,128,128,.12);font-size:12px;border:1px solid var(--ln);border-radius:10px;margin:8px 0;overflow:hidden}',
    '#rlcBox [hidden]{display:none!important}',
    '#rlcBox>summary{cursor:pointer;padding:8px 10px;display:flex;align-items:center;gap:8px;list-style:none;font-size:13px}',
    '#rlcBox>summary::-webkit-details-marker{display:none}#rlcBox>summary b{flex:1}',
    '#rlcChip{font-size:11px;padding:1px 8px;border-radius:99px;background:var(--sf)}',
    '#rlcChip.queued,#rlcChip.running{background:var(--ac);color:#fff}#rlcChip.ok{background:#16a34a;color:#fff}#rlcChip.bad{background:#dc2626;color:#fff}',
    '.rlc-in{padding:0 10px 10px}.rlc-mu{color:var(--mu)}.rlc-mono{font-family:ui-monospace,Menlo,Consolas,monospace}',
    '.rlc-b{font:inherit;font-size:12px;padding:5px 10px;border:1px solid var(--ln);border-radius:8px;background:transparent;color:inherit;cursor:pointer;margin:0}',
    '.rlc-b:hover:not(:disabled){border-color:var(--ac)}.rlc-b:disabled{opacity:.45;cursor:default}.rlc-b.pri{background:var(--ac);color:#fff;border-color:var(--ac)}.rlc-b.big{width:100%;padding:9px;font-size:14px;font-weight:600}',
    '.rlc-i{font:inherit;font-size:12px;padding:4px 6px;border:1px solid var(--ln);border-radius:6px;background:transparent;color:inherit;min-width:0;box-sizing:border-box}',
    '.rlc-conn{display:flex;align-items:center;gap:6px;padding:6px 10px;border-top:1px solid var(--ln);background:var(--sf)}',
    '#rlcDot{width:8px;height:8px;border-radius:50%;background:#999;flex:none}#rlcDot.ok{background:#16a34a}#rlcDot.bad{background:#dc2626}#rlcDot.chk{background:#d97706}',
    '#rlcConnTxt{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:11px}',
    '.rlc-conn-edit{padding:8px 10px;border-top:1px solid var(--ln);display:grid;grid-template-columns:60px 1fr;gap:6px;align-items:center}.rlc-conn-edit .full{grid-column:1/-1;display:flex;gap:8px;align-items:center;flex-wrap:wrap}',
    '.rlc-tabs{display:flex;border-top:1px solid var(--ln);border-bottom:1px solid var(--ln)}',
    '.rlc-tabs button{flex:1;padding:8px 4px;border:0;border-bottom:2px solid transparent;background:none;color:inherit;font:inherit;font-size:12px;cursor:pointer;opacity:.65}.rlc-tabs button.on{border-bottom-color:var(--ac);opacity:1;font-weight:600}',
    '.rlc-stat{margin:8px 10px 0;padding:6px 8px;border-radius:6px;background:var(--sf);font-size:11px;white-space:normal;word-break:break-word}.rlc-stat.bad{background:rgba(220,38,38,.14);color:#dc2626}',
    '.rlc-pane{padding:10px}.rlc-h{font-weight:600;margin:10px 0 5px;display:flex;align-items:center;gap:6px}.rlc-h:first-child{margin-top:0}',
    '.rlc-tasks{display:grid;grid-template-columns:1fr 1fr;gap:6px}.rlc-tasks .rlc-task:last-child:nth-child(odd){grid-column:1/-1}',
    '.rlc-task{display:grid;grid-template-columns:24px 1fr;column-gap:6px;text-align:left;padding:6px 8px;border:1px solid var(--ln);border-radius:8px;background:transparent;color:inherit;font:inherit;cursor:pointer}',
    '.rlc-task .ic{grid-row:1/3;font-size:18px;align-self:center}.rlc-task small{color:var(--mu);font-size:10.5px;line-height:1.25}.rlc-task.on{border-color:var(--ac);box-shadow:inset 0 0 0 1px var(--ac);background:rgba(109,40,217,.08)}',
    '.rlc-seg{display:flex;gap:6px;flex-wrap:wrap;align-items:center}.rlc-seg .rlc-b.on{border-color:var(--ac);box-shadow:inset 0 0 0 1px var(--ac);background:rgba(109,40,217,.08)}.rlc-seg .rlc-i{width:64px}',
    '.rlc-row{display:flex;align-items:center;gap:8px;margin:6px 0}.rlc-row>.lb{flex:none;width:56px;color:var(--mu)}.rlc-row .rlc-i{flex:1}.rlc-sw{display:flex;align-items:center;gap:6px;margin:6px 0;cursor:pointer}',
    '.rlc-adv{margin:8px 0;border:1px solid var(--ln);border-radius:8px;padding:4px 8px}.rlc-adv>summary{cursor:pointer;color:var(--mu);padding:3px 0}.rlc-gh{margin:8px 0 2px;font-size:11px;color:var(--mu);text-transform:uppercase;letter-spacing:.04em}',
    '.rlc-p{display:grid;grid-template-columns:1fr 84px 64px;gap:6px;align-items:center;margin:2px 0}.rlc-p .lb{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.rlc-p input[type=range]{width:100%;margin:0}.rlc-p.chg .lb{color:var(--ac);font-weight:600}.rlc-p.chg .lb::before{content:"● ";font-size:9px}',
    '.rlc-run{margin:10px 0 0;padding:8px;border:1px solid var(--ln);border-radius:8px;background:var(--sf)}.rlc-run .top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.rlc-run .badge{font-weight:600;padding:1px 8px;border-radius:99px;background:var(--ac);color:#fff}.rlc-run .badge.ok{background:#16a34a}.rlc-run .badge.bad{background:#dc2626}.rlc-run .top a{margin-left:auto}',
    '.rlc-bar{height:6px;border-radius:3px;background:rgba(128,128,128,.25);margin:7px 0;overflow:hidden}.rlc-bar i{display:block;height:100%;width:0;background:var(--ac);transition:width .6s}.rlc-bar i.ok{background:#16a34a}.rlc-bar i.bad{background:#dc2626}.rlc-run .acts{display:flex;gap:6px;align-items:center;flex-wrap:wrap}.rlc-run .acts label{flex:1;min-width:140px;font-size:11px;display:flex;gap:4px;align-items:center}',
    '.rlc-filter{display:flex;gap:4px;flex-wrap:wrap;margin-bottom:6px}.rlc-chip{font:inherit;font-size:11px;padding:2px 8px;border:1px solid var(--ln);border-radius:99px;background:transparent;color:inherit;cursor:pointer}.rlc-chip.on{background:var(--ac);border-color:var(--ac);color:#fff}',
    '.rlc-tools{display:flex;gap:6px;align-items:center;margin:6px 0}.rlc-tools .grow{flex:1}.rlc-list{max-height:280px;overflow-y:auto;display:flex;flex-direction:column;gap:5px;padding:1px}',
    '.rlc-card{border:1px solid var(--ln);border-radius:8px;padding:6px 8px;cursor:pointer;display:grid;grid-template-columns:1fr auto;gap:2px 8px}.rlc-card:hover{border-color:var(--ac)}.rlc-card.sel{border-color:var(--ac);box-shadow:inset 0 0 0 1px var(--ac);background:rgba(109,40,217,.08)}.rlc-card.isb{border-style:dashed;border-color:#e67e22;box-shadow:inset 0 0 0 1px #e67e22}',
    '.rlc-card .n{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.rlc-card .m{grid-column:1/-1;color:var(--mu);font-size:10.5px}.rlc-q{font-size:11px;font-weight:600;padding:0 7px;border-radius:99px;background:var(--sf);align-self:center}.rlc-q.hi{background:#16a34a;color:#fff}.rlc-q.mid{background:#d97706;color:#fff}.rlc-q.lo{background:#dc2626;color:#fff}',
    '.rlc-card .cmpb{border:0;background:none;color:var(--mu);cursor:pointer;font-size:13px;padding:0 2px}.rlc-card.isb .cmpb{color:#e67e22}.rlc-del{border:0;background:none;color:var(--mu);cursor:pointer;font-size:13px;padding:0 2px}.rlc-del:hover{color:#dc2626}.rlc-del:disabled{opacity:.4;cursor:default}.rlc-selbar{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;padding:6px 8px;border:1px solid var(--ln);border-radius:8px}.rlc-selbar b{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '#rlcBox details.rlc-sub{margin:6px 0;border-top:1px solid var(--ln);padding-top:6px}#rlcBox details.rlc-sub>summary{cursor:pointer;color:var(--mu)}',
    '#rlcBox table{border-collapse:collapse;font-size:10px;width:100%}.rlc-loopgrid{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px}.rlc-loopgrid label{display:flex;flex-direction:column;gap:2px;color:var(--mu);font-size:11px}'
  ].join('\n');
  function injectCss() { if ($('rlcCss')) return; var s = document.createElement('style'); s.id = 'rlcCss'; s.textContent = CSS; document.head.appendChild(s); }
  function stat(txt, bad) { var s = $('rlcStat'); if (!s) return; s.textContent = txt || ''; s.className = 'rlc-stat' + (bad ? ' bad' : ''); s.hidden = !txt; }
  function setLink(url) { var a = $('rlcRun'); if (!a) return; if (url) { a.href = url; a.hidden = false; } else a.hidden = true; }
  function showTab(name) {
    if (['train', 'pol', 'loop'].indexOf(name) < 0) name = 'train'; ST.tab = name;
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox [data-tab]'), function (b) { b.classList.toggle('on', b.getAttribute('data-tab') === name); });
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox [data-pane]'), function (p) { p.hidden = p.getAttribute('data-pane') !== name; });
    lsSet();
  }
  function relevant(p, task) { return !p.t || p.t.indexOf(task) >= 0; }
  function markParams() {
    var n = 0, task = $('rlcTask').value;
    PARAMS.forEach(function (p) {
      var row = document.querySelector('#rlcBox .rlc-p[data-k="' + p.k + '"]'); if (!row) return;
      var ch = Math.abs(parseFloat($('rlcP_' + p.k).value) - p.def) > 1e-12; row.classList.toggle('chg', ch); if (ch && relevant(p, task)) n++;
    });
    var e = $('rlcAdvN'); if (e) e.textContent = n ? '· ' + n + ' ' + tt('rc_changed') : '';
  }
  function syncTask() {   // highlight the task card, show only the parameters that matter for it
    var task = $('rlcTask').value;
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox .rlc-task'), function (b) { b.classList.toggle('on', b.getAttribute('data-task') === task); });
    PARAMS.forEach(function (p) { var row = document.querySelector('#rlcBox .rlc-p[data-k="' + p.k + '"]'); if (row) row.hidden = !relevant(p, task); });
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox .rlc-gh'), function (h) {
      var g = h.getAttribute('data-g'); h.hidden = !PARAMS.some(function (p) { return p.g === g && relevant(p, task); });
    });
    var lt = $('rlcLoopTask'); if (lt) lt.textContent = (TASK_ICON[task] || '') + ' ' + tt('rc_ts_' + task);
    markParams();
  }
  function updateMin() {
    var m = Math.round(clampNum($('rlcMin').value, 1, 340, 60)), eta = new Date(Date.now() + (m + 6) * 60000);
    $('rlcEta').textContent = tt('rc_eta') + ' ' + eta.toLocaleString([], { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' });
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox .rlc-pre'), function (b) { b.classList.toggle('on', +b.getAttribute('data-m') === m); });
  }
  function updateConn(state) {   // ro = no token (read only), chk, ok, bad
    var d = $('rlcDot'), t = $('rlcConnTxt'); if (!d || !t) return;
    d.className = state === 'ro' ? '' : state; t.textContent = (ST.repo || '?') + ' · ' + tt({ ro: 'rc_conn_ro', ok: 'rc_conn_ok', bad: 'rc_conn_bad', chk: 'rc_conn_checking' }[state] || 'rc_conn_ro');
  }
  async function verifyConn(manual) {
    readForm();
    if (!/^[\w.-]+\/[\w.-]+$/.test(ST.repo)) { updateConn('bad'); if (manual) stat(tt('rc_no_repo'), true); return; }
    if (!ST.token) { updateConn('ro'); if (manual) stat(tt('rc_no_token'), true); return; }
    updateConn('chk');
    try { await gh('/repos/' + ST.repo); updateConn('ok'); if (manual) stat(tt('rc_conn_ok')); } catch (e) { updateConn('bad'); stat(String(e.message || e), true); }
  }
  function runUI(state, ms, extra) {   // state: idle | queued | running | ok | bad
    var c = $('rlcRunCard'), chip = $('rlcChip'); if (!c) return;
    c.hidden = state === 'idle'; var b = $('rlcBadge'), fill = $('rlcBarFill');
    var label = state === 'idle' ? '' : state === 'queued' ? tt('rc_queued') : state === 'running' ? tt('rc_running') : state === 'ok' ? tt('rc_done_ok') : tt('rc_done_bad') + (extra || '');
    b.textContent = label; b.className = 'badge ' + state;
    var total = (+ST.min0 || +ST.minutes || 60) * 60000 + 300000, pct = state === 'ok' ? 100 : state === 'running' ? Math.min(97, 100 * ms / total) : state === 'bad' ? Math.min(100, 100 * ms / total) : 2;
    fill.style.width = pct.toFixed(1) + '%'; fill.className = state === 'ok' || state === 'bad' ? state : '';
    $('rlcElapsed').textContent = ms == null ? '' : tt('rc_elapsed') + ' ' + fmtDur(ms) + (state === 'running' ? ' · ' + tt('rc_left') + ' ' + fmtDur(Math.max(0, total - ms)) : '');
    $('rlcStop').disabled = !(state === 'queued' || state === 'running');
    if (chip) { chip.className = state === 'idle' ? '' : state; chip.textContent = state === 'idle' ? '' : state === 'ok' ? '✔' : state === 'bad' ? '✖' : label + (ms != null && state === 'running' ? ' ' + fmtDur(ms) : ''); }
  }
  function readForm() {
    ST.repo = ($('rlcRepo').value || '').trim(); ST.token = ($('rlcToken').value || '').trim(); ST.remember = $('rlcRem').checked; ST.auto = $('rlcAuto').checked;
    ST.task = $('rlcTask').value; ST.name = ($('rlcName').value || '').trim(); ST.minutes = $('rlcMin').value; ST.resume = $('rlcResume').checked; ST.seed = $('rlcSeed').value;
    if ($('rlcCtrlDt')) ST.ctrl_dt = $('rlcCtrlDt').value;
    PARAMS.forEach(function (p) {   // only what differs from the default is kept
      var v = $('rlcP_' + p.k).value, n = parseFloat(v);
      if (v === '' || !isFinite(n) || Math.abs(n - p.def) <= 1e-12) delete ST.params[p.k]; else ST.params[p.k] = v;
    });
  }
  function writeForm() {
    $('rlcRepo').value = ST.repo; $('rlcToken').value = ST.token; $('rlcRem').checked = !!ST.remember; $('rlcAuto').checked = ST.auto !== false;
    $('rlcTask').value = ST.task; $('rlcName').value = ST.name || ''; $('rlcMin').value = ST.minutes; $('rlcResume').checked = !!ST.resume; $('rlcSeed').value = ST.seed;
    if ($('rlcCtrlDt')) $('rlcCtrlDt').value = ST.ctrl_dt || '0.2';
    PARAMS.forEach(function (p) { var v = ST.params[p.k]; v = (v === undefined || v === '') ? p.def : v; $('rlcP_' + p.k).value = v; $('rlcR_' + p.k).value = v; });
  }
  function build() {
    var mb = $('mjbox'); if (!mb || $('rlcBox')) return false;
    injectCss();
    var d = document.createElement('details'); d.id = 'rlcBox'; d.open = true;
    var tasks = TASK_ORDER_UI.map(function (t) {
      return '<button type="button" class="rlc-task" data-task="' + t + '"><span class="ic">' + TASK_ICON[t] + '</span><b data-i18n="rc_ts_' + t + '"></b><small data-i18n="rc_th_' + t + '"></small></button>';
    }).join('');
    var pre = PRESETS.map(function (p) { return '<button type="button" class="rlc-b rlc-pre" data-m="' + p[0] + '" data-i18n="' + p[1] + '"></button>'; }).join('');
    var gname = { push: 'rc_g_push', rew: 'rc_g_rew', cmd: 'rc_g_cmd' }, adv = '';
    ['push', 'rew', 'cmd'].forEach(function (g) {
      adv += '<div class="rlc-gh" data-g="' + g + '" data-i18n="' + gname[g] + '"></div>';
      PARAMS.filter(function (p) { return p.g === g; }).forEach(function (p) {
        adv += '<div class="rlc-p" data-k="' + p.k + '"><span class="lb" data-i18n="p_' + p.k + '" data-i18n-title="p_' + p.k + '_t"></span>' +
          '<input type="range" id="rlcR_' + p.k + '" min="' + p.min + '" max="' + p.max + '" step="' + p.step + '">' +
          '<input type="number" class="rlc-i" id="rlcP_' + p.k + '" min="' + p.min + '" max="' + p.max + '" step="' + p.step + '"></div>';
      });
    });
    d.innerHTML =
      '<summary><b data-i18n="rc_title"></b><span id="rlcChip"></span></summary>' +
      '<div class="rlc-conn"><span id="rlcDot"></span><span id="rlcConnTxt" class="rlc-mono"></span><button type="button" id="rlcConnBtn" class="rlc-b" data-i18n="rc_conn_edit"></button></div>' +
      '<div id="rlcConnEdit" class="rlc-conn-edit" hidden>' +
      '<span class="rlc-mu" data-i18n="rc_repo"></span><input id="rlcRepo" class="rlc-i" type="text" spellcheck="false">' +
      '<span class="rlc-mu" data-i18n="rc_token" data-i18n-title="rc_token_t"></span><input id="rlcToken" class="rlc-i" type="password" autocomplete="off" spellcheck="false">' +
      '<div class="full"><label style="display:flex;gap:4px;align-items:center"><input id="rlcRem" type="checkbox" style="margin:0"><span data-i18n="rc_remember" data-i18n-title="rc_remember_t"></span></label>' +
      '<a href="https://github.com/settings/personal-access-tokens/new" target="_blank" rel="noopener" data-i18n="rc_new_token"></a>' +
      '<button type="button" id="rlcVerify" class="rlc-b" style="margin-left:auto" data-i18n="rc_conn_check"></button></div>' +
      '<div class="full rlc-mu" style="font-size:10.5px" data-i18n="rc_token_hint"></div></div>' +
      '<div class="rlc-tabs"><button type="button" data-tab="train" data-i18n="rc_tab_train"></button><button type="button" data-tab="pol"><span data-i18n="rc_tab_pol"></span> <span id="rlcTabPolN"></span></button><button type="button" data-tab="loop" data-i18n="rc_tab_loop"></button></div>' +
      '<div id="rlcStat" class="rlc-stat" hidden></div>' +
      // ---- train ----
      '<div class="rlc-pane" data-pane="train">' +
      '<div class="rlc-h" data-i18n="rc_task"></div><div class="rlc-tasks">' + tasks + '</div>' +
      '<select id="rlcTask" hidden><option>stand</option><option>walk</option><option>walk_ref</option><option>walk_lib</option><option>getup_back</option><option>getup_front</option></select>' +
      '<div class="rlc-h"><span data-i18n="rc_minutes" data-i18n-title="rc_minutes_t"></span><span id="rlcEta" class="rlc-mu" style="font-weight:400;margin-left:auto;font-size:11px"></span></div>' +
      '<div class="rlc-seg">' + pre + '<input id="rlcMin" class="rlc-i" type="number" min="1" max="340" step="1"><span class="rlc-mu">min</span></div>' +
      '<div class="rlc-row" style="margin-top:10px"><span class="lb" data-i18n="rc_name" data-i18n-title="rc_name_t"></span><input id="rlcName" class="rlc-i" type="text" maxlength="32" spellcheck="false" placeholder="auto"></div>' +
      '<label class="rlc-sw"><input id="rlcResume" type="checkbox" style="margin:0"><span data-i18n="rc_resume"></span></label>' +
      '<details class="rlc-adv"><summary><span data-i18n="rc_adv"></span> <span id="rlcAdvN"></span></summary>' + adv +
      '<div class="rlc-row" style="margin-top:8px"><span class="lb" data-i18n="rc_ctrl_dt" data-i18n-title="rc_ctrl_dt_t"></span><select id="rlcCtrlDt" class="rlc-i" style="max-width:150px;flex:none"><option value="0.2">0.2 s · 5 Hz</option><option value="0.1">0.1 s · 10 Hz</option><option value="0.05">0.05 s · 20 Hz</option><option value="0.02">0.02 s · 50 Hz</option></select></div>' +
      '<div class="rlc-row" style="margin-top:8px"><span class="lb" data-i18n="rc_seed"></span><input id="rlcSeed" class="rlc-i" type="number" min="0" step="1" style="max-width:100px;flex:none"><button type="button" id="rlcReset" class="rlc-b" style="margin-left:auto" data-i18n="rc_reset"></button></div></details>' +
      '<button type="button" id="rlcStart" class="rlc-b pri big" data-i18n="rc_start"></button>' +
      '<div id="rlcRunCard" class="rlc-run" hidden><div class="top"><span id="rlcBadge" class="badge"></span><span id="rlcElapsed" class="rlc-mono" style="font-size:11px"></span><a id="rlcRun" href="#" target="_blank" rel="noopener" hidden data-i18n="rc_run"></a></div>' +
      '<div class="rlc-bar"><i id="rlcBarFill"></i></div>' +
      '<div class="acts"><label><input id="rlcAuto" type="checkbox" style="margin:0"><span data-i18n="rc_auto"></span></label>' +
      '<button type="button" id="rlcRefresh" class="rlc-b" data-i18n="rc_refresh"></button><button type="button" id="rlcStop" class="rlc-b" data-i18n="rc_stop"></button></div></div>' +
      '</div>' +
      // ---- policies ----
      '<div class="rlc-pane" data-pane="pol" hidden>' +
      '<div id="rlcFilter" class="rlc-filter"></div>' +
      '<div class="rlc-tools"><button type="button" id="rlcLoadLatest" class="rlc-b pri" data-i18n="rc_load_latest"></button><span class="grow"></span>' +
      '<label class="rlc-mu" style="display:flex;gap:4px;align-items:center;font-size:11px"><input type="checkbox" id="rlcShowOld" style="margin:0"><span data-i18n="rc_show_old"></span></label>' +
      '<button type="button" id="rlcListRef" class="rlc-b" data-i18n-title="rc_list_t">↻</button></div>' +
      '<div id="rlcList" class="rlc-list"></div>' +
      '<div id="rlcSelBar" class="rlc-selbar" hidden><b id="rlcSelName"></b><a id="rlcSelRun" href="#" target="_blank" rel="noopener" hidden data-i18n="rc_run"></a>' +
      '<button type="button" id="rlcLoad" class="rlc-b pri" data-i18n="rc_load" data-i18n-title="rc_load_t"></button>' +
      '<button type="button" id="rlcSelDel" class="rlc-b" data-i18n="rc_del" data-i18n-title="rc_del_t"></button></div>' +
      '<div class="rlc-mu" style="font-size:10.5px" data-i18n="rc_list_hint"></div>' +
      '<select id="rlcSel" hidden></select><select id="rlcSelB" hidden></select>' +
      '<details id="rlcCmp" class="rlc-sub" open><summary data-i18n="rc_cmp"></summary>' +
      '<div class="rlc-row"><select id="rlcMetric" class="rlc-i" style="flex:none"><option value="len" data-i18n="rc_m_len"></option><option value="rew" data-i18n="rc_m_rew"></option></select></div>' +
      '<svg id="rlcChart" viewBox="0 0 300 130" style="width:100%;height:auto;display:block"></svg><div id="rlcCurveMsg" class="rlc-mu" style="font-size:10px;margin:2px 0"></div>' +
      '<div style="overflow-x:auto"><table id="rlcTable"></table></div></details>' +
      '</div>' +
      // ---- loop ----
      '<div class="rlc-pane" data-pane="loop" hidden>' +
      '<div class="rlc-mu" style="font-size:11px;margin-bottom:8px" data-i18n="rc_loop_intro"></div>' +
      '<div class="rlc-row"><span class="lb" style="width:auto" data-i18n="rc_task"></span><b id="rlcLoopTask"></b><span class="rlc-mu" style="font-size:10.5px" data-i18n="rc_loop_task_hint"></span></div>' +
      '<div class="rlc-loopgrid">' +
      '<label><span data-i18n="rc_loop_id"></span><input id="rlcLoopId" class="rlc-i" type="text" maxlength="20" spellcheck="false"></label>' +
      '<label><span data-i18n="rc_loop_k"></span><input id="rlcLoopK" class="rlc-i" type="number" min="1" max="6" step="1"></label>' +
      '<label><span data-i18n="rc_loop_min"></span><input id="rlcLoopMin" class="rlc-i" type="number" min="1" max="330" step="1"></label>' +
      '<label><span data-i18n="rc_loop_gens"></span><input id="rlcLoopGens" class="rlc-i" type="number" min="1" max="100" step="1"></label>' +
      '<label><span data-i18n="rc_loop_pat"></span><input id="rlcLoopPat" class="rlc-i" type="number" min="1" max="20" step="1"></label></div>' +
      '<div style="display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 6px"><button type="button" id="rlcLoopStart" class="rlc-b pri" data-i18n="rc_loop_start"></button>' +
      '<button type="button" id="rlcLoopStop" class="rlc-b" data-i18n="rc_loop_stop" data-i18n-title="rc_loop_stop_t"></button>' +
      '<button type="button" id="rlcLoopRef" class="rlc-b" data-i18n="rc_loop_refresh"></button></div>' +
      '<div id="rlcLoopStat" class="rlc-mono" style="font-size:11px;white-space:normal;word-break:break-word"></div>' +
      '<div style="overflow-x:auto"><table id="rlcLoopTable"></table></div></div>';
    mb.insertAdjacentElement('afterend', d);
    return true;
  }
  function wire() {
    $('rlcStart').onclick = start; $('rlcStop').onclick = cancel; $('rlcRefresh').onclick = function () { refresh(true); };
    $('rlcLoad').onclick = function () { loadSelected(); }; $('rlcSelDel').onclick = function () { deletePolicy(entryById($('rlcSel').value)); }; $('rlcListRef').onclick = function () { refreshList(); }; $('rlcLoadLatest').onclick = loadLatest;
    $('rlcConnBtn').onclick = function () { var e = $('rlcConnEdit'); e.hidden = !e.hidden; }; $('rlcVerify').onclick = function () { verifyConn(true); };
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox [data-tab]'), function (b) { b.onclick = function () { showTab(b.getAttribute('data-tab')); }; });
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox .rlc-task'), function (b) { b.onclick = function () { var s = $('rlcTask'); s.value = b.getAttribute('data-task'); s.dispatchEvent(new Event('change')); }; });
    Array.prototype.forEach.call(document.querySelectorAll('#rlcBox .rlc-pre'), function (b) { b.onclick = function () { $('rlcMin').value = b.getAttribute('data-m'); readForm(); lsSet(); updateMin(); }; });
    $('rlcMin').addEventListener('input', updateMin);
    var so = $('rlcShowOld'); so.checked = SHOW_OLD; so.addEventListener('change', function () { SHOW_OLD = so.checked; try { localStorage.setItem('rlc_showold', SHOW_OLD ? '1' : '0'); } catch (e) { /* ignore */ } fillSelect($('rlcSel'), false, $('rlcSel').value); fillSelect($('rlcSelB'), true, $('rlcSelB').value); renderTable(); drawChart(); });
    $('rlcMetric').addEventListener('change', drawChart);
    $('rlcReset').onclick = function (e) { e.preventDefault(); ST.params = {}; ST.seed = 0; writeForm(); markParams(); lsSet(); };
    $('rlcTask').addEventListener('change', function () {
      var old = ST.task; readForm();
      // a name that starts with the previous task follows the new task (walk-foo -> stand-foo); a name that is only for the old task would be misleading
      if (old && ST.task !== old && ST.name && ST.name.indexOf(old) === 0 && !/^[A-Za-z0-9]/.test(ST.name.slice(old.length) || ' ')) { ST.name = ST.task + ST.name.slice(old.length); $('rlcName').value = ST.name; }
      syncTask(); loopHint(); lsSet();
    });
    PARAMS.forEach(function (p) {
      var r = $('rlcR_' + p.k), n = $('rlcP_' + p.k);
      r.addEventListener('input', function () { n.value = r.value; readForm(); lsSet(); markParams(); });
      n.addEventListener('change', function () { var v = clampNum(n.value, p.min, p.max, p.def); n.value = v; r.value = v; readForm(); lsSet(); markParams(); });
    });
    $('rlcLoopStart').onclick = loopStart; $('rlcLoopStop').onclick = loopStop; $('rlcLoopRef').onclick = function () { loopRefresh(false); };
    forIds(['rlcLoopId', 'rlcLoopK', 'rlcLoopMin', 'rlcLoopGens', 'rlcLoopPat'], function (el) { el.addEventListener('change', function () { readLoop(); lsSet(); }); });
    forIds(['rlcRepo', 'rlcToken', 'rlcRem', 'rlcAuto', 'rlcName', 'rlcMin', 'rlcResume', 'rlcSeed', 'rlcCtrlDt'], function (el) { el.addEventListener('change', function () { readForm(); lsSet(); }); });
    forIds(['rlcRepo', 'rlcToken'], function (el) { el.addEventListener('change', function () { branchCache = {}; verifyConn(false); }); });
  }
  function forIds(ids, f) { ids.forEach(function (id) { var el = $(id); if (el) f(el); }); }

  // ---- actions ----
  function needRepo() { readForm(); if (!/^[\w.-]+\/[\w.-]+$/.test(ST.repo)) { stat(tt('rc_no_repo'), true); return false; } return true; }
  async function start() {
    if (busy || !needRepo()) return;
    if (!ST.token) { stat(tt('rc_no_token'), true); $('rlcConnEdit').hidden = false; $('rlcToken').focus(); return; }
    if (ST.name && (!NAME_RE.test(ST.name) || ST.name === 'legacy')) { stat(tt('rc_bad_name'), true); return; }
    busy = true; setLink('');
    try {
      var ref = await defaultBranch(ST.repo), inputs = buildInputs(ST), t0 = Date.now();
      await gh('/repos/' + ST.repo + '/actions/workflows/train.yml/dispatches', { method: 'POST', body: { ref: ref, inputs: inputs } });
      ST.runId = 0; ST.t0 = t0; ST.task0 = inputs.task; ST.min0 = +inputs.minutes; lsSet(); stat(tt('rc_started')); runUI('queued', 0); schedule(4000);
    } catch (e) { stat(String(e.message || e), true); } finally { busy = false; }
  }
  async function cancel() {
    if (!needRepo()) return; if (!ST.runId) { stat(tt('rc_no_run'), true); return; }
    try { await gh('/repos/' + ST.repo + '/actions/runs/' + ST.runId + '/cancel', { method: 'POST' }); stat(tt('rc_cancelled')); schedule(5000); }
    catch (e) { stat(String(e.message || e), true); }
  }
  function schedule(ms) { clearTimeout(timer); timer = setTimeout(function () { refresh(false); }, ms); }
  async function refresh(manual) {
    if (!needRepo()) return;
    try {
      var run = null, tracking = !!ST.t0;   // auto-load the policy only when the run finished while we were following it
      if (ST.runId) run = await (await gh('/repos/' + ST.repo + '/actions/runs/' + ST.runId)).json();
      else {
        var l = await (await gh('/repos/' + ST.repo + '/actions/workflows/train.yml/runs?event=workflow_dispatch&per_page=10')).json();
        var runs = (l.workflow_runs || []).filter(function (r) { return !ST.t0 || Date.parse(r.created_at) >= ST.t0 - 120000; });
        run = runs[0] || null;
        if (!run) { if (manual || !ST.t0) stat(tt('rc_no_run')); if (ST.t0 && !manual) schedule(8000); return; }
        ST.runId = run.id; ST.task0 = ST.t0 ? ST.task0 : ST.task; lsSet();
      }
      setLink(run.html_url); stat('');
      var ms = Date.now() - Date.parse(run.run_started_at || run.created_at);
      if (run.status === 'completed') {
        clearTimeout(timer); ST.t0 = 0; lsSet();
        if (run.conclusion === 'success') {
          runUI('ok', ms);
          var en = await refreshList(String(run.id), ST.task0);
          if (tracking && en && ST.auto) { showTab('pol'); await loadEntry(en); } else if (tracking) stat(tt('rc_done_ready'));
        } else { runUI('bad', ms, run.conclusion); }
      } else {
        runUI(run.status === 'queued' || run.status === 'waiting' || run.status === 'pending' ? 'queued' : 'running', ms);
        schedule(ST.token ? 20000 : 70000);   // 60 unauthenticated API calls / hour
      }
    } catch (e) { stat(String(e.message || e), true); }
  }

  // ---- policy list (policies/index.json), comparison table, learning curve ----
  var RAW = 'https://raw.githubusercontent.com/';
  function rawBase(path) { return RAW + ST.repo + '/policies/' + path + '/'; }
  async function fetchJson(url) {
    var r = await fetch(url + '?t=' + Date.now());   // the query string bypasses the 5 min cache of raw.githubusercontent.com
    if (r.status === 404) return null; if (!r.ok) throw new Error(tt('rc_ehttp') + ' ' + r.status);
    return r.json();
  }
  function validEntry(e) { return e && typeof e === 'object' && typeof e.path === 'string' && PATH_RE.test(e.path) && TASKS.indexOf(e.task) >= 0; }
  function entryById(id) { for (var i = 0; i < IDX.length; i++) if (IDX[i].path === id) return IDX[i]; return null; }
  function evalTxt(e) { if (typeof e.score === 'number') return tt('rc_score') + ' ' + e.score.toFixed(2); if (typeof e.success === 'number') return tt('rc_success') + ' ' + Math.round(100 * e.success) + '%'; return typeof e.eval_mean_len === 'number' ? Math.round(e.eval_mean_len) + '/' + (e.eval_max_len || '?') : '-'; }
  function cfgTxt(e) { var k = Object.keys(e.cfg || {}); return k.length ? k.map(function (x) { return x + '=' + e.cfg[x]; }).join(', ') : tt('rc_default'); }
  function whenTxt(e) {   // local date + time, e.g. 11-03 18:30
    var d = e.finished_at ? new Date(e.finished_at) : null; if (!d || isNaN(d)) return e.finished_at ? String(e.finished_at).slice(0, 10) : '';
    var p = function (n) { return (n < 10 ? '0' : '') + n; }; return p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
  }
  // The list shows what the GitHub Actions runs really published (policies/index.json): newest first, grouped by task, one short line each.
  // Old-format policies (obs 43 / 65, 20 ms, from before the unified layout) are hidden unless the checkbox is ticked.
  var SHOW_OLD = false; try { SHOW_OLD = localStorage.getItem('rlc_showold') === '1'; } catch (e) { SHOW_OLD = false; }
  var TASK_ORDER = ['walk', 'walk_lib', 'stand', 'walk_ref', 'getup_back', 'getup_front'];
  function isNewFmt(e) { return e.obs_dim === 68 || e.obs_dim === 74; }   // unified layouts: 68 (no accelerometer) and 74 (+ accelerometer block), both run by web/policy-sim.js
  function visIdx() { return IDX.filter(function (e) { return SHOW_OLD || isNewFmt(e); }); }
  function label(e) {   // name · result · date time (+ [old] for old-format ones)
    return (e.name || e.path) + ' · ' + evalTxt(e) + ' · ' + whenTxt(e) + (isNewFmt(e) ? '' : ' · ' + tt('rc_fmt_old'));
  }
  function fillSelect(sel, withNone, keep) {
    sel.textContent = '';
    if (withNone) { var o0 = document.createElement('option'); o0.value = ''; o0.textContent = tt('rc_none'); sel.appendChild(o0); }
    var V = visIdx();
    TASK_ORDER.concat(Object.keys(V.reduce(function (m, e) { m[e.task] = 1; return m; }, {})).filter(function (t) { return TASK_ORDER.indexOf(t) < 0; })).forEach(function (t) {
      var L = V.filter(function (e) { return e.task === t; }); if (!L.length) return;
      var g = document.createElement('optgroup'); g.label = tt('rc_t_' + t) + ' (' + L.length + ')';
      L.forEach(function (e) { var o = document.createElement('option'); o.value = e.path; o.textContent = label(e); g.appendChild(o); });
      sel.appendChild(g);
    });
    if (!V.length && !withNone) { var oe = document.createElement('option'); oe.value = ''; oe.textContent = tt('rc_empty'); sel.appendChild(oe); }
    if (keep && entryById(keep) && (SHOW_OLD || isNewFmt(entryById(keep)))) sel.value = keep;
  }
  function quality(e) { if (typeof e.success === 'number') return e.success; if (typeof e.eval_mean_len === 'number' && e.eval_max_len > 0) return e.eval_mean_len / e.eval_max_len; return null; }
  function selectPath(path) { var sel = $('rlcSel'); if (sel) sel.value = path; renderTable(); drawChart(); }
  function renderList() {
    var box = $('rlcList'); if (!box) return;
    var V = visIdx(), hid = IDX.length - V.length, sel = $('rlcSel').value, selB = $('rlcSelB').value, fl = $('rlcFilter');
    $('rlcTabPolN').textContent = V.length ? '(' + V.length + ')' : '';
    fl.textContent = '';
    [''].concat(TASK_ORDER_UI).forEach(function (t) {
      var n = t ? V.filter(function (e) { return e.task === t; }).length : V.length; if (t && !n && FLT !== t) return;
      var b = document.createElement('button'); b.type = 'button'; b.className = 'rlc-chip' + (FLT === t ? ' on' : '');
      b.textContent = (t ? TASK_ICON[t] + ' ' + tt('rc_ts_' + t) : tt('rc_all')) + ' ' + n; b.onclick = function () { FLT = t; renderList(); }; fl.appendChild(b);
    });
    box.textContent = '';
    var L = V.filter(function (e) { return !FLT || e.task === FLT; });
    if (!L.length) { var m = document.createElement('div'); m.className = 'rlc-mu'; m.style.padding = '8px 2px'; m.textContent = V.length ? tt('rc_no_match') : tt('rc_empty'); box.appendChild(m); }
    L.forEach(function (e) {
      var c = document.createElement('div'); c.className = 'rlc-card' + (e.path === sel ? ' sel' : '') + (e.path === selB ? ' isb' : ''); c.tabIndex = 0;
      var n = document.createElement('span'); n.className = 'n'; n.textContent = (TASK_ICON[e.task] || '') + ' ' + (e.name || e.path);
      var right = document.createElement('span'); right.style.cssText = 'display:flex;gap:4px;align-items:center';
      var q = quality(e), qb = document.createElement('span'); qb.className = 'rlc-q' + (q == null ? '' : q >= 0.8 ? ' hi' : q >= 0.5 ? ' mid' : ' lo'); qb.textContent = evalTxt(e);
      var cb = document.createElement('button'); cb.type = 'button'; cb.className = 'cmpb'; cb.textContent = '⇄'; cb.title = tt('rc_cmp_t');
      cb.onclick = function (ev) { ev.stopPropagation(); $('rlcSelB').value = e.path === $('rlcSelB').value ? '' : e.path; renderList(); drawChart(); };
      var db = document.createElement('button'); db.type = 'button'; db.className = 'rlc-del'; db.textContent = '🗑'; db.setAttribute('data-path', e.path);
      db.disabled = !!deleteJobs[e.path]; db.title = deleteJobs[e.path] ? tt('rc_del_running') : tt('rc_del_t');
      db.onclick = function (ev) { ev.stopPropagation(); deletePolicy(e); };
      right.appendChild(qb); right.appendChild(cb); right.appendChild(db);
      var meta = document.createElement('span'); meta.className = 'm';
      meta.textContent = [whenTxt(e), e.timesteps != null ? (e.timesteps / 1e6).toFixed(1) + 'M ' + tt('rc_xaxis') : '', e.minutes ? e.minutes + ' min' : '', isNewFmt(e) ? '' : tt('rc_fmt_old')].filter(Boolean).join(' · ');
      c.appendChild(n); c.appendChild(right); c.appendChild(meta);
      c.onclick = function () { selectPath(e.path); }; c.ondblclick = function () { selectPath(e.path); loadEntry(e); };
      c.onkeydown = function (ev) { if (ev.target !== c) return; if (ev.key === 'Enter') { selectPath(e.path); loadEntry(e); } else if (ev.key === ' ') { ev.preventDefault(); selectPath(e.path); } };
      box.appendChild(c);
    });
    if (hid > 0) { var h = document.createElement('div'); h.className = 'rlc-mu'; h.style.cssText = 'font-size:10.5px;padding:2px'; h.textContent = tt('rc_hidden_old') + hid; box.appendChild(h); }
    var cur = entryById(sel), bar = $('rlcSelBar'); bar.hidden = !cur;
    if (cur) { $('rlcSelName').textContent = (cur.name || cur.path) + ' · ' + cur.task; var ra = $('rlcSelRun'); if (cur.run_url) { ra.href = cur.run_url; ra.hidden = false; } else ra.hidden = true; var sd = $('rlcSelDel'); if (sd) { sd.disabled = !!deleteJobs[cur.path]; sd.title = deleteJobs[cur.path] ? tt('rc_del_running') : tt('rc_del_t'); } }
  }
  async function loadLatest() {
    readForm(); if (!IDX.length) await refreshList(); var V = visIdx(), t = FLT || ST.task, e = V.filter(function (x) { return x.task === t; })[0] || V[0];
    if (!e) { stat(tt('rc_pick'), true); return; }
    selectPath(e.path); await loadEntry(e);
  }
  async function refreshList(runId, task, quiet) {   // -> the entry of that run (or the newest of `task`), selected in the list
    if (!needRepo()) return null;
    try {
      Object.keys(DELETED).forEach(function (p) { if (Date.now() - DELETED[p] > 120000) delete DELETED[p]; });
      var j = await fetchJson(RAW + ST.repo + '/policies/index.json');
      IDX = (j && Array.isArray(j.policies) ? j.policies.filter(validEntry) : []).filter(function (e) {
        var t = DELETED[e.path]; return !t || Date.now() - t > 120000;   // a just-deleted policy can still be in the raw CDN for a few seconds
      });
      IDX.sort(function (x, y) { return String(y.finished_at || '').localeCompare(String(x.finished_at || '')); });   // newest first
      if (!j) {   // branch from before named policies existed: policies/<task>/{policy.onnx,meta.json}
        for (var t of ['walk', 'stand']) { var m = await fetchJson(RAW + ST.repo + '/policies/' + t + '/meta.json'); if (m) IDX.push({ id: t, path: t, task: t, name: 'latest', eval_mean_len: m.eval_mean_len, eval_max_len: m.eval_max_len, finished_at: m.finished_at, cfg: m.cfg, timesteps: m.timesteps, minutes: m.minutes, run_url: m.run_url }); }
      }
    } catch (e) { if (!quiet) stat(String(e.message || e), true); return null; }
    var keepA = $('rlcSel').value, keepB = $('rlcSelB').value, pick = null;
    if (runId) IDX.forEach(function (e) { if (!pick && String(e.run_id) === String(runId)) pick = e; });
    if (!pick && runId && task) IDX.forEach(function (e) { if (!pick && e.task === task) pick = e; });   // list is newest first
    fillSelect($('rlcSel'), false, pick ? pick.path : keepA); fillSelect($('rlcSelB'), true, keepB);
    renderTable(); drawChart();
    return pick || entryById($('rlcSel').value);
  }
  function renderTable() {
    renderList();
    var t = $('rlcTable'); t.textContent = ''; if (!visIdx().length) return;
    var sel = $('rlcSel').value, heads = ['th_name', 'th_task', 'th_min', 'th_steps', 'th_eval', 'th_score', 'th_base', 'th_cfg'];
    var hr = document.createElement('tr');
    heads.forEach(function (k) { var th = document.createElement('th'); th.textContent = tt(k); th.style.cssText = 'text-align:left;padding:1px 3px;border-bottom:1px solid #999;white-space:nowrap'; hr.appendChild(th); });
    t.appendChild(hr);
    visIdx().forEach(function (e) {
      var tr = document.createElement('tr'); tr.style.cursor = 'pointer'; if (e.path === sel) tr.style.fontWeight = 'bold';
      [e.name || e.path, e.task, e.minutes != null ? e.minutes : '-', e.timesteps != null ? (e.timesteps / 1e6).toFixed(2) + 'M' : '-', typeof e.success === 'number' ? tt('rc_success') + ' ' + Math.round(100 * e.success) + '%' : typeof e.eval_mean_len === 'number' ? Math.round(e.eval_mean_len) + '/' + (e.eval_max_len || '?') : '-', typeof e.score === 'number' ? e.score.toFixed(3) : '-', typeof e.baseline_mean_len === 'number' ? Math.round(e.baseline_mean_len) : '-', cfgTxt(e)].forEach(function (v) {
        var td = document.createElement('td'); td.textContent = String(v); td.style.cssText = 'padding:1px 3px;border-bottom:1px solid rgba(128,128,128,.3)'; tr.appendChild(td);
      });
      tr.onclick = function () { $('rlcSel').value = e.path; renderTable(); drawChart(); };
      t.appendChild(tr);
    });
  }
  async function getCurve(e) {
    if (!e) return null; if (e.path in CURVES) return CURVES[e.path];
    var c = null; try { c = await fetchJson(rawBase(e.path) + 'curve.json'); } catch (x) { c = null; }
    if (!Array.isArray(c) || !c.length) c = null; CURVES[e.path] = c; return c;
  }
  var SVGNS = 'http://www.w3.org/2000/svg';
  function svgEl(name, attrs, text) { var n = document.createElementNS(SVGNS, name); for (var k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; return n; }
  function drawChart() {
    var svg = $('rlcChart'), msg = $('rlcCurveMsg'), tok = ++chartTok; if (!svg) return;
    var A = entryById($('rlcSel').value), B = entryById($('rlcSelB').value), metric = $('rlcMetric').value === 'rew' ? 'rew' : 'len';
    svg.textContent = ''; msg.textContent = '';
    if (!A) return;
    Promise.all([getCurve(A), getCurve(B)]).then(function (cs) {
      if (tok !== chartTok) return;   // a newer selection was made meanwhile
      var series = [[A, cs[0], '#2e86de'], [B, cs[1], '#e67e22']].filter(function (x) { return x[0] && x[1]; });
      if (!series.length) { msg.textContent = tt('rc_nocurve'); return; }
      var L = 36, R = 6, Tp = 14, Bt = 18, W = 300, H = 130, xmax = 1, ymin = 0, ymax = metric === 'len' ? 0 : -Infinity;
      series.forEach(function (x) { x[1].forEach(function (p) { xmax = Math.max(xmax, p.t); ymax = Math.max(ymax, p[metric]); ymin = Math.min(ymin, p[metric]); }); });
      if (metric === 'len') series.forEach(function (x) { ymax = Math.max(ymax, x[0].eval_max_len || 0); });
      if (!(ymax > ymin)) ymax = ymin + 1;
      var X = function (t) { return L + (W - L - R) * t / xmax; }, Y = function (v) { return H - Bt - (H - Bt - Tp) * (v - ymin) / (ymax - ymin); };
      svg.appendChild(svgEl('line', { x1: L, y1: Y(ymin), x2: W - R, y2: Y(ymin), stroke: '#888', 'stroke-width': 0.6 }));
      svg.appendChild(svgEl('line', { x1: L, y1: Tp, x2: L, y2: Y(ymin), stroke: '#888', 'stroke-width': 0.6 }));
      var fmt = function (v) { return Math.abs(v) >= 100 ? String(Math.round(v)) : String(Math.round(v * 10) / 10); };
      svg.appendChild(svgEl('text', { x: L - 3, y: Tp + 3, 'text-anchor': 'end', 'font-size': 8, fill: 'currentColor' }, fmt(ymax)));
      svg.appendChild(svgEl('text', { x: L - 3, y: Y(ymin), 'text-anchor': 'end', 'font-size': 8, fill: 'currentColor' }, fmt(ymin)));
      svg.appendChild(svgEl('text', { x: W - R, y: H - 6, 'text-anchor': 'end', 'font-size': 8, fill: 'currentColor' }, (xmax / 1e6).toFixed(2) + 'M ' + tt('rc_xaxis')));
      series.forEach(function (x, i) {
        svg.appendChild(svgEl('polyline', { points: x[1].map(function (p) { return X(p.t).toFixed(1) + ',' + Y(p[metric]).toFixed(1); }).join(' '), fill: 'none', stroke: x[2], 'stroke-width': 1.2 }));
        svg.appendChild(svgEl('text', { x: L + 4 + i * 110, y: 9, 'font-size': 8, fill: x[2] }, (x[0].name || x[0].path) + ' (' + x[0].task + ')'));
      });
      msg.textContent = tt('rc_curve_note');
    });
  }
  async function loadEntry(e) {
    if (!e) { stat(tt('rc_pick'), true); return; }
    var base = rawBase(e.path), bust = '?t=' + Date.now();
    try {
      stat(tt('rc_loading'));
      var pr = await fetch(base + 'policy.onnx' + bust); if (!pr.ok) throw new Error(tt('rc_ehttp') + ' ' + pr.status);
      var files = [new File([await pr.arrayBuffer()], 'policy.onnx')];
      // reference walk / get-up policies need the reference they were trained against; velocity-walk policies (and older 'walk' ones, which were reference walks) try it optionally
      var needRef = e.task === 'walk_ref' || e.task === 'walk_lib' || e.task.indexOf('getup') === 0, rr = (needRef || e.task === 'walk') ? await fetch(base + 'ref.json' + bust) : null;
      if (rr && rr.ok) files.push(new File([await rr.text()], 'ref.json')); else if (needRef) throw new Error(tt('rc_ehttp') + ' ' + (rr ? rr.status : '?'));
      var mr = await fetch(base + 'meta.json' + bust), mo = null;   // the real meta has gait_period / ctrl_dt / cfg; fall back to the index entry
      if (mr && mr.ok) { try { mo = await mr.json(); } catch (x) { mo = null; } }
      if (!mo || !mo.task) mo = { task: e.task, cfg: e.cfg || {} };
      files.push(new File([JSON.stringify(mo)], 'meta.json'));
      if (!window.MJSIM) throw new Error('MJSIM not available');
      if (!MJSIM.on) MJSIM.toggle();   // the policy runs in the physics mode
      await MJSIM.loadPolicy(files);
      if (MJSIM.pol && MJSIM.pol.sess) stat(tt('rc_loaded') + ' ' + (e.name || e.path) + ' (' + e.task + ') · ' + (typeof e.score === 'number' || typeof e.success === 'number' ? evalTxt(e) : tt('rc_eval') + ' ' + evalTxt(e) + ' ' + tt('rc_steps')) + (e.finished_at ? ' · ' + e.finished_at : ''));
      if (e.run_url) setLink(e.run_url);
    } catch (x) { stat(String(x.message || x), true); }
  }
  async function loadSelected() { if (!needRepo()) return; var e = entryById($('rlcSel').value); if (!e && !IDX.length) await refreshList(); e = e || entryById($('rlcSel').value); await loadEntry(e); }

  // ---- delete a published policy (delete-policy.yml) ----
  function dropPolicy(path) {   // remove it locally right away; refreshList keeps hiding it until the raw CDN has the new index
    DELETED[path] = Date.now();
    IDX = IDX.filter(function (x) { return x.path !== path; });
    delete CURVES[path];
    var a = $('rlcSel'), b = $('rlcSelB');
    if (a && a.value === path) a.value = '';
    if (b && b.value === path) b.value = '';
    if (a) fillSelect(a, false, a.value);
    if (b) fillSelect(b, true, b.value);
    renderTable();
  }
  function setDeleteBusy(path, busy) {
    Array.prototype.forEach.call(document.querySelectorAll('#rlcList .rlc-del'), function (b) {
      if (b.getAttribute('data-path') === path) { b.disabled = busy; b.title = busy ? tt('rc_del_running') : tt('rc_del_t'); }
    });
    var sb = $('rlcSelDel'), cur = entryById($('rlcSel').value);
    if (sb && cur && cur.path === path) { sb.disabled = busy; sb.title = busy ? tt('rc_del_running') : tt('rc_del_t'); }
  }
  async function deletePolicy(e) {
    if (!e) { stat(tt('rc_pick'), true); return; }
    if (deleteJobs[e.path]) { stat(tt('rc_del_running') + ' ' + (e.name || e.path)); return; }   // only the same policy is blocked
    if (!needRepo()) return;
    if (!ST.token) { stat(tt('rc_del_no_token'), true); $('rlcConnEdit').hidden = false; $('rlcToken').focus(); return; }
    var name = e.name || e.path;
    if (!window.confirm(tt('rc_del_confirm').replace('{name}', function () { return name; }))) return;
    var job = deleteJobs[e.path] = { t0: Date.now(), attempts: 0, timer: 0, dispatching: true };
    setDeleteBusy(e.path, true);
    try {
      var ref = await defaultBranch(ST.repo);
      await gh('/repos/' + ST.repo + '/actions/workflows/delete-policy.yml/dispatches', { method: 'POST', body: { ref: ref, inputs: { path: e.path, confirm: 'DELETE' } } });
      job.dispatching = false;
      stat(tt('rc_del_started') + ' ' + name);
      pollDelete(e.path, name);   // follow this one; another policy can be deleted at the same time
    } catch (x) {
      if (deleteJobs[e.path] === job) delete deleteJobs[e.path];
      setDeleteBusy(e.path, false);
      stat(String(x.message || x), true);
    }
  }
  function findDeleteRun(path, t0) {
    return gh('/repos/' + ST.repo + '/actions/workflows/delete-policy.yml/runs?event=workflow_dispatch&per_page=20').then(function (r) { return r.json(); }).then(function (l) {
      var want = 'delete policy ' + path;
      return (l.workflow_runs || []).filter(function (r) {
        return (r.display_title || '') === want && Date.parse(r.created_at) >= t0 - 120000;   // run-name in delete-policy.yml
      })[0] || null;
    });
  }
  function pollDelete(path, name) {
    var job = deleteJobs[path]; if (!job || job.dispatching) return;
    clearTimeout(job.timer);
    job.timer = setTimeout(async function () {
      if (!deleteJobs[path]) return;
      job.attempts++;
      try {
        // the branch index is the authoritative "is it gone?" signal (and it also works when the run API lags)
        var j = await fetchJson(RAW + ST.repo + '/policies/index.json');
        var gone = !!(j && Array.isArray(j.policies) && !j.policies.some(function (p) { return p && p.path === path; }));
        if (gone) { finishDelete(path, name, true); return; }
        var run = await findDeleteRun(path, job.t0);
        if (run && run.status === 'completed') {
          if (run.conclusion === 'success') finishDelete(path, name, true);   // trust the workflow; dropPolicy hides it until the raw index catches up
          else finishDelete(path, name, false, run.conclusion);
          return;
        }
        if (job.attempts >= 100) { finishDelete(path, name, false, null, true); return; }   // 100 x 3 s = 5 min
        stat(tt('rc_del_running') + ' ' + name);
        pollDelete(path, name);
      } catch (x) {
        if (job.attempts >= 100) { finishDelete(path, name, false, null, true); return; }
        pollDelete(path, name);
      }
    }, 3000);
  }
  function finishDelete(path, name, ok, why, slow) {
    var job = deleteJobs[path]; if (job) clearTimeout(job.timer);
    delete deleteJobs[path];
    setDeleteBusy(path, false);
    if (ok) {
      stat(tt('rc_del_ok') + ' ' + name);
      dropPolicy(path);
      setTimeout(function () { refreshList(null, null, true); }, 8000);   // sync after the raw CDN has the new index
    } else if (slow) stat(tt('rc_del_timeout') + ' ' + name, true);
    else stat(tt('rc_del_bad') + (why || '') + ' ' + name, true);
  }

  // ---- auto loop (autoloop.yml): start / stop / follow policies/loop/<task>/<id>/state.json ----
  var LOOP_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$/;
  function loopId() { return LOOP.id || taskOf(ST.task) + '-1'; }   // empty = <task>-1, so different tasks never share a loop (same-name runs are serialized by GitHub)
  function loopHint() { var e = $('rlcLoopId'); if (e) e.placeholder = taskOf($('rlcTask') ? $('rlcTask').value : ST.task) + '-1'; }
  function readLoop() { LOOP.id = ($('rlcLoopId').value || '').trim(); LOOP.k = $('rlcLoopK').value; LOOP.min = $('rlcLoopMin').value; LOOP.gens = $('rlcLoopGens').value; LOOP.pat = $('rlcLoopPat').value; }
  function writeLoop() { $('rlcLoopId').value = LOOP.id; $('rlcLoopK').value = LOOP.k; $('rlcLoopMin').value = LOOP.min; $('rlcLoopGens').value = LOOP.gens; $('rlcLoopPat').value = LOOP.pat; }
  function loopStat(txt, bad) { var e = $('rlcLoopStat'); if (!e) return; e.textContent = txt; e.style.color = bad ? '#c0392b' : ''; }
  function loopInputs() {
    return { loop_id: loopId(), task: taskOf(ST.task), candidates: String(Math.round(clampNum(LOOP.k, 1, 6, 3))), minutes: String(Math.round(clampNum(LOOP.min, 1, 330, 330))),
      max_generations: String(Math.round(clampNum(LOOP.gens, 1, 100, 10))), patience: String(Math.round(clampNum(LOOP.pat, 1, 20, 3))), seed: String(Math.max(0, Math.round(clampNum(ST.seed, 0, 1e9, 0)))),
      auto_next: 'true' };   // keep chaining generations after this one finishes (the workflow default is also true)
  }
  async function activeLoopRuns() {   // autoloop runs that are not finished (needs the API; works without a token for a public repo, within the 60 / h limit)
    var l = await (await gh('/repos/' + ST.repo + '/actions/workflows/autoloop.yml/runs?per_page=20')).json();
    return (l.workflow_runs || []).filter(function (r) { return r.status !== 'completed'; });
  }
  async function loopStart() {
    if (busy || !needRepo()) return; readLoop();
    if (!ST.token) { stat(tt('rc_no_token'), true); loopStat(tt('rc_no_token'), true); return; }
    if (!LOOP_RE.test(loopId())) { loopStat(tt('rc_bad_loop'), true); return; }
    busy = true; lsSet();
    try {
      var ref = await defaultBranch(ST.repo);
      var inputs = loopInputs(), st0 = null;
      try { st0 = await fetchJson(RAW + ST.repo + '/policies/loop/' + taskOf(ST.task) + '/' + loopId() + '/state.json'); } catch (e) { st0 = null; }
      if (st0 && st0.stopped) inputs.restart = 'true';   // a stopped loop would otherwise make the whole run fail: resume it instead
      await gh('/repos/' + ST.repo + '/actions/workflows/autoloop.yml/dispatches', { method: 'POST', body: { ref: ref, inputs: inputs } });
      loopStat((inputs.restart ? tt('rc_loop_restarting') + String(st0.reason || '') + ' · ' : '') + tt('rc_loop_started')); clearTimeout(loopTimer); loopTimer = setTimeout(function () { loopRefresh(true); }, 20000);
    } catch (e) { loopStat(String(e.message || e), true); } finally { busy = false; }
  }
  async function loopStop() {
    if (!needRepo()) return; if (!ST.token) { loopStat(tt('rc_no_token'), true); return; }
    try {
      var runs = await activeLoopRuns(), n = 0;
      for (var i = 0; i < runs.length; i++) { try { await gh('/repos/' + ST.repo + '/actions/runs/' + runs[i].id + '/cancel', { method: 'POST' }); n++; } catch (e) { /* already finished */ } }
      clearTimeout(loopTimer); loopStat(tt('rc_loop_stopped_n') + n);
    } catch (e) { loopStat(String(e.message || e), true); }
  }
  function loopRender(st) {
    var c = st.champion, hist = (Array.isArray(st.history) ? st.history : []).slice(-12).reverse();
    var head = tt('rc_loop_gen') + ' ' + st.gen + '/' + st.max_gens + ' · ' + tt('rc_loop_champ') + ' ' + (c ? c.id + ' ' + tt('rc_score') + ' ' + Number(c.score).toFixed(3) : '-') + ' · ' + tt('rc_loop_pat_s') + ' ' + st.patience + '/' + st.patience_max;
    var t = $('rlcLoopTable'); t.textContent = ''; var hr = document.createElement('tr');
    ['th_gen', 'th_name', 'th_score', 'th_push', 'th_tilt', 'th_x', 'th_ok', 'th_cfg'].forEach(function (k) { var th = document.createElement('th'); th.textContent = tt(k); th.style.cssText = 'text-align:left;padding:1px 3px;border-bottom:1px solid #999;white-space:nowrap'; hr.appendChild(th); });
    t.appendChild(hr);
    hist.forEach(function (h) {
      var tr = document.createElement('tr'); if (h.accepted) tr.style.fontWeight = 'bold';
      var f = function (v, d) { return typeof v === 'number' ? v.toFixed(d) : '-'; };
      [h.gen, h.id, h.failed ? 'x' : f(h.score, 3), f(h.push_mean, 2), f(h.tilt_mean, 1), f(h.x_mean, 3), h.accepted ? '✔' : '', Object.keys(h.cfg || {}).map(function (k) { return k + '=' + h.cfg[k]; }).join(' ')].forEach(function (v) {
        var td = document.createElement('td'); td.textContent = String(v); td.style.cssText = 'padding:1px 3px;border-bottom:1px solid rgba(128,128,128,.3)'; tr.appendChild(td);
      });
      t.appendChild(tr);
    });
    return head;
  }
  async function loopRefresh(auto) {
    if (!needRepo()) return; readLoop(); if (!LOOP_RE.test(loopId())) { loopStat(tt('rc_bad_loop'), true); return; }
    try {
      var st = await fetchJson(RAW + ST.repo + '/policies/loop/' + taskOf(ST.task) + '/' + loopId() + '/state.json');
      if (!st || typeof st !== 'object') { loopStat(tt('rc_loop_none')); if (auto) { clearTimeout(loopTimer); loopTimer = setTimeout(function () { loopRefresh(true); }, 90000); } return; }
      var head = loopRender(st), tail = '';
      if (st.stopped) tail = ' · ⏹ ' + String(st.reason || '') + tt('rc_loop_restart_hint');
      else if (ST.token) { var act = await activeLoopRuns(); tail = act.length ? ' · ▶ ' + tt('rc_loop_running') : ' · ⏸ ' + tt('rc_loop_idle'); }
      loopStat(head + tail);
      var cn = st.champion ? st.champion.name : ''; if (cn && cn !== loopChamp) { loopChamp = cn; refreshList(null, null, true); }   // a new champion is also in the policy list above
      clearTimeout(loopTimer); if (!st.stopped) loopTimer = setTimeout(function () { loopRefresh(true); }, 90000);
    } catch (e) { loopStat(String(e.message || e), true); }
  }

  function init() {
    if (!build()) return;
    addI18n(); var s = lsGet();
    ST.repo = s.repo || guessRepo(); ST.remember = !!s.remember; ST.token = s.token || '';
    ST.task = taskOf(s.task); ST.name = s.name || ''; ST.minutes = s.minutes || 330; ST.resume = s.resume !== false; ST.seed = s.seed || 0; ST.ctrl_dt = s.ctrl_dt || '0.2'; ST.params = s.pv === PARAMS_VER ? (s.params || {}) : {};
    ST.runId = s.runId || 0; ST.t0 = s.t0 || 0; ST.task0 = s.task0 || ST.task;
    ST.tab = s.tab || 'train'; ST.auto = s.auto !== false; ST.min0 = s.min0 || 0;
    if (typeof applyLang === 'function') applyLang();
    // (a saved loop name 'auto1' is the old shared default and is treated as empty = <task>-1)
    if (s.loop && typeof s.loop === 'object') { LOOP.id = s.loop.id === 'auto1' ? '' : String(s.loop.id || ''); LOOP.k = s.loop.k || LOOP.k; LOOP.min = s.loop.min || LOOP.min; LOOP.gens = s.loop.gens || LOOP.gens; LOOP.pat = s.loop.pat || LOOP.pat; }
    writeForm(); writeLoop(); loopHint(); wire(); syncTask(); updateMin(); showTab(ST.tab); updateConn(ST.token ? 'chk' : 'ro'); if (ST.token) verifyConn(false); refreshList(null, null, true);   // the list of already trained policies (public repo: no token needed)
    if (ST.t0 && ST.runId) { $('rlcBox').open = true; showTab('train'); runUI('running', 0); refresh(false); }   // a run was in progress when the page was closed
  }
  window.RLCLOUD = { buildInputs: buildInputs, PARAMS: PARAMS, state: ST, start: start, refresh: refresh, refreshList: refreshList, loadEntry: loadEntry, loadSelected: loadSelected, drawChart: drawChart, cancel: cancel, init: init, loopStart: loopStart, loopStop: loopStop, loopRefresh: loopRefresh, loopInputs: loopInputs, deletePolicy: deletePolicy };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
