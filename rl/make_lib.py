"""Build the reference library of the walk_lib task: rl/ref/lib.json (run from the repo root, needs node):
    python rl/make_lib.py
Entries come from the official .ubx actions (actions/<id>.ubx, converted by rl/make_ref.mjs): stand = zero pose, forward, back, sidestep left / right,
turn left / right.  Each reference is trimmed to start at its first moving frame (the q_init stance) and gets a CLOSED loop window [a, b) (q[b] == q[a], same
velocity) that repeats while the command is held; the sidesteps / turns are one closed cycle, forward / back use the official gait loop.
Then the nominal speeds (vx, vy, wz) of the entries are MEASURED by replaying every reference open-loop (zero residual) in the training simulation."""
import os, sys, json, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE); sys.path.insert(0, HERE)
SRC = [('fwd', '1508999860568', (300, 490)), ('back', '1510818256622', 'auto'), ('left', '1508999547240', None), ('right', '1508999801028', None), ('turnl', '1508999477476', None), ('turnr', '1508999731737', None)]

def convert(act, dst): subprocess.run(['node', os.path.join(HERE, 'make_ref.mjs'), 'actions/' + act + '.ubx', os.path.relpath(dst, PKG)], check=True, stdout=subprocess.DEVNULL)   # make_ref.mjs joins both paths onto the repo root

def closed_gait_loop(q, lo=80, period=(150, 230)):   # a gait loop: q[b] == q[a] and the same velocity there, 3 - 4.6 s long; the first (earliest) one after the start-up
    for a in range(lo, len(q) - 20 - period[0]):
        for b in range(a + period[0], min(a + period[1] + 1, len(q) - 20)):
            if np.abs(q[b] - q[a]).max() < 1e-9 and np.abs((q[b + 1] - q[b]) - (q[a + 1] - q[a])).max() < 1e-9: return a, b
    raise SystemExit('no closed gait loop found')

def build():
    lib = [dict(name='stand')]; tmp = os.path.join(HERE, 'ref', '_tmp_lib'); os.makedirs(tmp, exist_ok=True)
    for name, act, loop in SRC:
        dst = os.path.join(tmp, name + '.json'); convert(act, dst); R = json.load(open(dst)); q = np.array(R['q']); dt = R.get('dt', 0.02)
        mv = np.where(np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-9)[0]; lead = max(0, int(mv[0]) - 1)
        if loop is None: loop = (lead, int(mv[-1]) + 1)            # one closed cycle: stance -> action -> stance
        elif loop == 'auto': loop = closed_gait_loop(q)
        a, b = loop; assert np.abs(q[b] - q[a]).max() < 1e-9, name
        lib.append(dict(name=name, source=act + '.ubx', dt=dt, loop=[a - lead, b - lead], q=q[lead:].round(6).tolist()))
        print('%-6s %s: %d frames (%.1f s) after trimming %d still frames, loop [%d, %d) = %.2f s' % (name, act, len(q) - lead, (len(q) - lead) * dt, lead, a - lead, b - lead, (b - a) * dt))
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    return lib

def measure(path):
    import alpha2_env as E
    env = E.make_env('walk_lib', randomize=False, push=False, seed=0, ref=path); res = {}
    for i, name in enumerate(E.LIB_NAMES[1:], 1):
        ax = (i - 1) // 2; sign = 1.0 if (i - 1) % 2 == 0 else -1.0; u = np.zeros(3); u[ax] = sign * 1.0; env.cmd_fixed = tuple(u); env.reset(seed=0); X = []
        for t in range(env.EP):
            R = env.d.xmat[1].reshape(3, 3); X.append((env.d.qpos[0], env.d.qpos[1], np.arctan2(R[1, 0], R[0, 0])))
            _, _, te, tr, _ = env.step(np.zeros(20))
            if te or tr: break
        X = np.array(X); X[:, 2] = np.unwrap(X[:, 2]); n = len(X); T = E.CTRL_DT; i0 = int(min(n - 1, 10 / T)) if n > 60 else 0   # skip the first 10 s (start-up) when the episode is long enough
        dxy = X[-1, :2] - X[i0, :2]; yaw = X[-1, 2] - X[i0, 2]   # unwrapped: a turn entry makes several half-turns
        c, s = np.cos(X[i0, 2]), np.sin(X[i0, 2]); fwd = c * dxy[0] + s * dxy[1]; lat = -s * dxy[0] + c * dxy[1]; dur = (n - 1 - i0) * T
        v = (fwd / dur, lat / dur, yaw / dur) if dur > 1 else (0, 0, 0); res[name] = dict(v=[float(x) for x in v], survived_s=float(n * T), fell=bool(te))
        print('%-6s open-loop replay: survived %.1f s%s, v = (%+.4f m/s, %+.4f m/s, %+.4f rad/s)' % (name, n * T, ' (FELL)' if te else '', *v))
    return res

if __name__ == '__main__':
    out = os.path.join(HERE, 'ref', 'lib.json'); lib = build(); json.dump(dict(nominal=[1.0, 1.0, 1.0], lib=lib), open(out, 'w'))
    m = measure(out)
    nom = [(abs(m['fwd']['v'][0]) + abs(m['back']['v'][0])) / 2, (abs(m['left']['v'][1]) + abs(m['right']['v'][1])) / 2, (abs(m['turnl']['v'][2]) + abs(m['turnr']['v'][2])) / 2]   # one symmetric command per axis
    sg = [m['fwd']['v'][0] > 0 > m['back']['v'][0], m['left']['v'][1] > 0 > m['right']['v'][1], m['turnl']['v'][2] > 0 > m['turnr']['v'][2]]
    print('nominal speeds (vx m/s, vy m/s, wz rad/s) = mean |v| of both directions:', [round(x, 4) for x in nom], '  directions as named (+x fwd, +y left, +wz ccw):', sg); assert all(sg), 'an entry moves the wrong way - swap it in SRC'
    import alpha2_env as E; json.dump(dict(nominal=[round(x, 5) for x in nom], blend=E.LIB_BLEND, deadband=E.LIB_DEADBAND, measured=m, lib=lib), open(out, 'w')); print('wrote', out, os.path.getsize(out) // 1024, 'kB')
