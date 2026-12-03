"""Non-default control periods: derived plant constants + a short rollout of every task.
  python rl/test_ctrl_dt.py                         # 50 ms (20 Hz)
  ALPHA2_CTRL_DT=0.02 python rl/test_ctrl_dt.py     # 20 ms (50 Hz, the smoothest)
The default 200 ms (5 Hz, real-robot floor) is covered by rl/test_env.py."""
import os, sys, math
os.environ.setdefault('ALPHA2_CTRL_DT', '0.05')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import alpha2_env as E
dt = float(os.environ['ALPHA2_CTRL_DT'])
assert abs(E.CTRL_DT - dt) < 1e-9, (E.CTRL_DT, dt)
assert E.DECIM == round(dt / E.PHYS_DT)
assert E.MOVE_MS == max(20, int(math.floor(dt * 1000 * 1.05 + 0.5)))
assert E.MOVE_STEPS == int(math.floor(E.MOVE_MS / 2 + 0.5))   # same rounding as the JS players
assert E.STEP_DEG_MAX == math.floor(300 * E.MOVE_MS / 1000)
assert (E.EP_STAND, E.EP_WALK) == (round(10 / dt), round(20 / dt))
assert (E.CMD_EVERY, E.PUSH_EVERY, E.RECOVER_STEPS) == (round(4 / dt), round(2 / dt), round(1.6 / dt))
for task in E.TASKS:
    env = E.make_env(task, randomize=False, push=False, seed=0)
    o, _ = env.reset(seed=0)
    assert o.shape == (E.OBS_DIM,), (task, o.shape)
    for _ in range(5):
        o, r, te, tr, _ = env.step(np.zeros(20))
    assert np.all(np.isfinite(o)), task
    assert env.EP >= 5, task
print('ctrl_dt %g s: decim %d, move %d ms / %d steps, step %.0f deg, EP %d/%d, cmd %d, push %d, recover %d'
      % (E.CTRL_DT, E.DECIM, E.MOVE_MS, E.MOVE_STEPS, E.STEP_DEG_MAX, E.EP_STAND, E.EP_WALK, E.CMD_EVERY, E.PUSH_EVERY, E.RECOVER_STEPS))
print('ALL CTRL_DT TESTS PASSED')
