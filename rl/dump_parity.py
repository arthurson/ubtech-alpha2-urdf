"""Dump env states + the expected observation / ctrl of every task for the JS parity test (web/tools/test-policy.mjs):
  python rl/dump_parity.py /tmp/parity.json && node web/tools/test-policy.mjs /tmp/parity.json"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpha2_env as E

import mujoco
n = E.DECIM; out = {'q0': None, 'consts': dict(cdt=E.CTRL_DT, decim=E.DECIM, move_steps=E.MOVE_STEPS, step_deg=E.STEP_DEG_MAX, gait=E.GAIT_PERIOD), 'tasks': {}, 'seq_idx': [0, 1, n // 2, n // 2 + 1, n - 2, n - 1]}
rng = np.random.default_rng(0); orig_step = mujoco.mj_step
for task in E.TASKS:
    env = E.make_env(task, randomize=False, push=False, seed=0); o, _ = env.reset(seed=0); out['q0'] = env.q0.tolist(); rows = []
    if task == 'walk': env.cmd_fixed = (0.04, -0.02, 0.3)
    n_total = 0
    while len(rows) < (60 if task == 'walk_lib' else 14):   # walk_lib: also the states right after an entry switch (command change), with the pre-switch state recorded
        a = rng.uniform(-1, 1, 20) * 0.7 * env.MASK              # the action the (mock) policy outputs in this state (the exported ONNX multiplies by the joint mask, so locked joints output 0)
        if n_total % 9 == 0 or n_total < 3 or (task == 'walk_lib' and getattr(env, 'sel_pre', None) is not None):   # states along the rollout (also across the loop wrap / reference end)
            row = dict(k=env.t, qpos=env.d.qpos[env.qadr].tolist(), xmat=env.d.xmat[1].tolist(), prev=env.prev.tolist(), cmd=env.command().tolist(), obs=env._obs().tolist(), action=a.tolist(),
                       lib=(dict(entry=env.entry, k0=env.k0, **dict(zip(('entry_pre', 'k0_pre', 'bfrom_pre'), (lambda p: (p[0], p[1], p[2].tolist()))(env.sel_pre or (env.entry, env.k0, env.bfrom))))) if task == 'walk_lib' else None),
                       delta=(env.SCALE * np.clip(a, -1, 1)).tolist(), lo=env.lo.tolist(), hi=env.hi.tolist(), cur=env.cur.tolist(), sp=env.sp.tolist(), gdir=env.g_obs.tolist(), accel=env.acc.tolist(), accel_prev=env.acc_prev.tolist())
            seq = []                                                # ctrl written before physics step k of this control step (what the actuators are driven with)
            def spy(m, d, *aa, **kk): seq.append(d.ctrl[env.act].copy()); return orig_step(m, d, *aa, **kk)
            mujoco.mj_step = spy
            try: o, r, te, tr, _ = env.step(a)
            finally: mujoco.mj_step = orig_step
            row['cmd_out'] = env.cur.tolist(); row['sp_out'] = env.sp.tolist(); row['sensor_out'] = env.d.sensordata[:3].tolist(); row['gdir_out'] = env.g_obs.tolist(); row['accel_out'] = env.acc.tolist(); row['accel_prev_out'] = env.acc_prev.tolist(); row['ctrl_seq'] = [seq[i].tolist() for i in out['seq_idx']]
            rows.append(row)
        else: o, r, te, tr, _ = env.step(rng.uniform(-1, 1, 20) * 0.5)
        n_total += 1
        if te or tr: o, _ = env.reset(seed=n_total)
        if n_total > 900: break
    ref = None
    if task in ('walk_ref', 'walk_lib', 'getup_back', 'getup_front'): ref = json.load(open(os.path.join(E.PKG, 'rl', 'ref', E.REF_DEFAULT[task])))
    out['tasks'][task] = dict(rows=rows, ref=ref, gait=float(getattr(env, 'GAIT_PERIOD', E.GAIT_PERIOD)))
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else '/tmp/parity.json', 'w'))
print('dumped', {t: len(v['rows']) for t, v in out['tasks'].items()})
