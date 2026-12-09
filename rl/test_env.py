"""Checks of the unified observation / 200 ms control step / servo + sensor model / velocity walk (needs mujoco):  python rl/test_env.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpha2_env as E

assert E.CTRL_DT == 0.2 and E.DECIM * E.PHYS_DT == E.CTRL_DT and E.MOVE_MS == 210 and E.MOVE_STEPS == 105 and E.STEP_DEG_MAX == 63
L = E.OBS_LAYOUT
for task in E.TASKS:
    env = E.make_env(task, randomize=False, push=False, seed=0); o, _ = env.reset(seed=0)
    assert o.shape == (E.OBS_DIM,) and env.observation_space.shape == (E.OBS_DIM,) and o.dtype == np.float32, task
    q = env.d.qpos[env.qadr]
    assert np.allclose(o[slice(*L['q'])], np.radians(env.cur) - env.q0, atol=1e-6) and not o[slice(*L['prev_action'])].any(), task   # the observation is the COMMANDED pose
    assert np.allclose(env.cur, np.round(env.cur)), task
    if task in ('stand', 'walk', 'walk_ref'): assert np.abs(q - np.radians(env.cur)).max() < np.radians(1.0), task   # (lying get-up poses sag against the floor: that is the point of observing the command)
    g = env.d.xmat[1].reshape(3, 3).T @ [0, 0, -1.0]; assert np.allclose(o[slice(*L['gravity'])], g, atol=(1e-6 if task in ('stand', 'walk', 'walk_ref') else 0.05)), task   # get-up: the sensor reading after the settle
    acc, accp = o[slice(*L['acc'])], o[slice(*L['acc_prev'])]
    assert np.allclose(acc, accp) and abs(np.linalg.norm(acc) - 1) < 0.05 and np.allclose(acc / np.linalg.norm(acc), o[slice(*L['gravity'])], atol=1e-5), task   # at rest: 1 g, same as one step ago, gravity = its direction
    if task in ('stand', 'walk'): assert not o[slice(*L['target'])].any(), 'no reference -> target block is zero'
    else: assert np.allclose(o[slice(*L['target'])], env.target(0) - env.q0, atol=1e-6)
    a = np.full(20, 0.5); o2, *_ = env.step(a); assert np.allclose(o2[slice(*L['prev_action'])], 0.5 * env.MASK)   # locked joints (head, hands) of stand / walk ignore the action
    print(task, 'obs ok')

# velocity walk: the command is in the observation, held for 4 s, resampled, never zero-range; fixed command works
env = E.make_env('walk', randomize=True, push=False, seed=5); o, _ = env.reset(seed=5); seen = [tuple(o[43:46])]
for t in range(1, 41 * 5):
    o, r, te, tr, _ = env.step(np.zeros(20))
    if te or tr: o, _ = env.reset()
    if t % E.CMD_EVERY == 0 and tuple(o[43:46]) != seen[-1]: seen.append(tuple(o[43:46]))
c = np.array(seen); assert len(seen) > 4
assert (np.abs(c[:, 0]) <= E.CFG['cmd_vx'] + 1e-9).all() and (np.abs(c[:, 1]) <= E.CFG['cmd_vy'] + 1e-9).all() and (np.abs(c[:, 2]) <= E.CFG['cmd_wz'] + 1e-9).all()
assert (np.abs(c).sum(1) == 0).any() and (np.abs(c).sum(1) > 0).any() and (c[:, 0] < 0).any() and (c[:, 1] < 0).any() and (c[:, 2] < 0).any() and (c[:, 0] > 0).any()
env = E.make_env('walk', randomize=False, push=False, seed=0); env.cmd_fixed = (0.04, -0.02, 0.3); o, _ = env.reset(seed=0)
for _ in range(E.CMD_EVERY + 1): o, *_ = env.step(np.zeros(20))
assert np.allclose(o[43:46], [0.04, -0.02, 0.3]); print('walk command ok:', len(seen), 'different commands seen')

# clock: free running, period GAIT_PERIOD (walk uses the official 3.8 s loop; stand uses 1 s)
env = E.make_env('walk', randomize=False, push=False, seed=0); o, _ = env.reset(seed=0); assert np.allclose(o[46:48], [0, 1])
assert env.GAIT_PERIOD == 3.8 and E.GAIT_PERIOD == 1.0
n = int(round(env.GAIT_PERIOD / E.CTRL_DT))
for _ in range(n): o, *_ = env.step(np.zeros(20))
assert np.allclose(o[46:48], [0, 1], atol=1e-6); print('gait clock ok')

# the zero-residual replay of the official forward walk still walks (reference resampled from 50 Hz to the 100 ms step)
print('ref resampling: walk_ref zero residual travels', end=' ')
env = E.make_env('walk_ref', randomize=False, push=False, seed=0); env.reset(seed=0)
while True:
    _, r, te, tr, _ = env.step(np.zeros(20))
    if te or tr: break
assert not te and 0.2 < env.d.qpos[0] < 0.35, env.d.qpos[0]; print('x = %.3f m in %d steps (official walk replayed at 5 Hz)' % (env.d.qpos[0], env.t))

# push: held push_steps * 0.02 s, in the first physics steps of a control step
E.CFG.update(push_force=10.0, push_steps=2.0, push_prob=1.0)
import mujoco; orig = mujoco.mj_step; log = []
def spy(m, d, *a, **k): log.append(float(np.abs(d.xfrc_applied[1, :2]).sum()) > 0); return orig(m, d, *a, **k)
env = E.make_env('stand', randomize=False, push=True, seed=0); env.reset(seed=0); mujoco.mj_step = spy
for t in range(E.PUSH_EVERY): env.step(np.zeros(20))
mujoco.mj_step = orig
on = sum(log); assert on == 20, on          # 2 * 0.02 s / 0.002 s = 20 physics steps
assert log[:E.PUSH_EVERY // 2 * E.DECIM].count(True) == 0 and log[E.PUSH_EVERY // 2 * E.DECIM: E.PUSH_EVERY // 2 * E.DECIM + 20] == [True] * 20
print('push duration ok: %d physics steps = %.0f ms' % (on, on * E.PHYS_DT * 1000))

# ---- servo model: whole degrees, speed envelope, linear move over MOVE_MS, latency, commanded (not simulated) observation ----
import mujoco
orig = mujoco.mj_step; seq = []
def spy(m, d, *a, **k): seq.append(d.ctrl[env.act].copy()); return orig(m, d, *a, **k)
env = E.make_env('stand', randomize=False, push=False, seed=0); o, _ = env.reset(seed=0); assert (env.cur == 0).all() and (env.sp == 0).all()
a = np.zeros(20); a[3] = 0.1234; a[5] = 1.0                      # target 0.3*0.1234 rad = 2.12 deg -> 2; 0.3 rad = 17.19 deg -> 17
cmd = env.cmd_of(env.target(0) + env.SCALE * a); assert cmd[3] == 2 and cmd[5] == np.clip(17, env.lo_deg[5], env.hi_deg[5]) and (cmd[[i for i in range(20) if i not in (3, 5)]] == 0).all()
env.cur[:] = 0; big = env.q0 + np.radians(200.0); c2 = env.cmd_of(big); assert np.allclose(c2, np.minimum(E.STEP_DEG_MAX, env.hi_deg)), c2   # speed envelope: 63 deg per step
env.cur[:] = 0; mujoco.mj_step = spy; seq.clear(); env.step(a); mujoco.mj_step = orig
S = np.array(seq); assert len(S) == E.DECIM
j = 3; tgt = np.radians(2.0); f = lambda k: min(1.0, (k + 1) / E.MOVE_STEPS)
assert np.allclose(S[:, j], [tgt * f(k) for k in range(E.DECIM)], atol=1e-12), 'linear move over MOVE_MS'
assert S[-1, j] < tgt and np.isclose(env.sp[j], tgt * E.DECIM / E.MOVE_STEPS), 'not yet there at the end of the step (210 ms move > 200 ms period)'
assert (env.cur == cmd).all()
o2 = env._obs(); assert np.allclose(o2[:20], np.radians(env.cur) - env.q0)                                   # obs = commanded, not qpos
env.lat = 10; env.cur[:] = 0; env.sp[:] = 0; mujoco.mj_step = spy; seq.clear(); env.step(a); mujoco.mj_step = orig
S = np.array(seq); assert (S[:10, 3] == 0).all() and S[10, 3] > 0, 'command arrives `lat` physics steps late'
print('servo model ok: whole degrees, 63 deg/step envelope, %d-step linear move, latency, commanded obs' % E.MOVE_STEPS)

# ---- randomisation: servo zero error, accelerometer, per-body / CoM / kp; deterministic without it ----
env = E.make_env('stand', randomize=True, push=False, seed=3); o, _ = env.reset(seed=3)
assert np.abs(env.zero_off).max() > 0 and np.abs(env.zero_off).max() <= np.radians(3.0) + 1e-12 and (np.abs(env.m.body_ipos[1] - env.nom['ipos'][1]) > 0).any()
g0 = o[40:43].copy()
for _ in range(5): o, *_ = env.step(np.zeros(20))
assert np.isfinite(o).all() and abs(np.linalg.norm(o[40:43]) - 1) < 1e-6
env2 = E.make_env('stand', randomize=False, push=False, seed=3); e2, _ = env2.reset(seed=3); assert not env2.zero_off.any() and np.allclose(e2[40:43], [0, 0, -1], atol=1e-3)
print('randomisation ok')

# ---- accelerometer block: one instantaneous sample per control step through the commanded head angles; acc_prev = the sample one step earlier; invalid samples are held ----
env = E.make_env('walk', randomize=False, push=False, seed=0); env.cmd_fixed = (0.03, 0, 0); o, _ = env.reset(seed=0); L = E.OBS_LAYOUT; prev_acc = o[slice(*L['acc'])].copy(); mags = []
for t in range(30):
    o, *_ = env.step(np.zeros(20)); acc, accp = o[slice(*L['acc'])], o[slice(*L['acc_prev'])]
    assert np.allclose(accp, prev_acc, atol=1e-6), 'acc_prev is last step\'s acc'; prev_acc = acc.copy(); mags.append(float(np.linalg.norm(acc)))
    f = env.d.sensordata[:3]; hb = env.head_to_base(-f / E.G, np.radians(env.cur[E.HEAD_YAW]), np.radians(env.cur[E.HEAD_PITCH]))
    if E.ACC_MIN <= np.linalg.norm(f) <= E.ACC_MAX: assert np.allclose(acc, hb, atol=1e-6), 'acc = -f/g rotated by the head angles'
    assert np.allclose(o[slice(*L['gravity'])], acc / np.linalg.norm(acc), atol=1e-5)
assert max(mags) - min(mags) > 1e-4, 'the length of acc is not forced to 1 (it carries the dynamics)'
# head angles matter: with the head yawed 40 deg the same reading maps to a rotated vector
v = np.array([0.3, -0.2, 1.0]); r0 = E.Alpha2Env.head_to_base(v, 0, 0); assert np.allclose(r0, v); r1 = E.Alpha2Env.head_to_base(v, np.radians(40), 0)
assert np.isclose(np.linalg.norm(r1), np.linalg.norm(v)) and not np.allclose(r1[:2], v[:2]) and np.isclose(r1[2], v[2])
env = E.make_env('stand', randomize=False, push=False, seed=0); env.reset(seed=0); env.step(np.zeros(20)); keep = env.acc.copy()
env.d.sensordata[:3] = [0, 0, 0.5]; env._sense(); assert np.allclose(env.acc, keep), 'invalid sample (free fall) -> keep the last acc'
print('accelerometer block ok')
print('ALL ENV TESTS PASSED')
