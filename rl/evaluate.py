"""Strict policy evaluation (CPU). The training-time eval only reports survival, which saturates (even the untrained baseline survives),
so this measures what actually differs:
  clean : n episodes without pushes  -> survival rate, forward distance x, lateral drift |y|, mean / max tilt, mean torque
  push  : a push of F newtons held for `--push-steps` x 0.02 s (default 5 = 0.1 s = half of a 200 ms control step) while moving, 4 directions x seeds,
          for each F in --forces  -> survival rate per force, their mean (push_mean) and the force where survival crosses 50 % (push_f50)
  score : one number in 0..1 used by rl/autoloop.py to rank policies (see score()).
Evaluation seeds are fixed (independent of the training seed) so scores of different policies are comparable.
  python rl/evaluate.py --model rl/out/model.zip --task walk --out rl/out/eval.json
  python rl/evaluate.py --baseline --task walk --out rl/out/eval_baseline.json      # zero action (= replay of the reference for walk_ref)
walk (velocity task) is evaluated with a constant forward command of 0.75 * cmd_vx; clean['x_target'] = the distance that command asks for."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ALPHA2_CFG', '{}')
import alpha2_env as E
from scoring import score, f50

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
FORCES = [6, 8, 10, 12, 14]   # N, 5 physics steps.  Was [8, 12, 16, 20, 26]: 16 / 20 / 26 N were 0 % for EVERY policy (the zero-residual reference and all trained ones), so 3 of 5 points of the push score could not change.
                               # Scores from before this change are not comparable (the auto loop re-evaluates its baseline with the same forces).
_G = {}


def _init(model_path, task, ref):
    _G.update(task=task, ref=ref)
    if model_path:
        from stable_baselines3 import PPO
        import torch; torch.set_num_threads(1)
        _G['model'] = PPO.load(model_path, device='cpu')


def _sec(x): return max(1, int(round(x / E.CTRL_DT)))                                      # seconds -> control steps (episode timing is in seconds, so it follows CTRL_DT)


def _push(env, vec, push_steps):
    """hit the base with `vec` N for push_steps x 0.02 s through the env's own push (exact duration inside the control step; a plain xfrc_applied would last whole control steps)"""
    env.pvec = vec; env.pleft = push_steps * 0.02; env.since_push = 0


def _env(seed):
    return E.make_env(_G['task'], ref=_G['ref'], seed=seed, push=False)


def _episode_getup(job):
    """get-up tasks: success = standing during the last 0.5 s; a push (force held nsteps control steps) hits the standing robot 0.6 s after the reference ends"""
    seed, force, direc, nsteps = job
    env = _env(seed); o, _ = env.reset(seed=seed); vec = np.array(DIRS[direc], float) * force; t_push = env.T + _sec(0.6); stood, tq = [], []
    for t in range(env.EP):
        if force > 0 and t == t_push: _push(env, vec, nsteps)
        a = _G['model'].predict(o, deterministic=True)[0] if 'model' in _G else np.zeros(20)
        o, _, te, tr, _ = env.step(a); stood.append(env.standing()); tq.append(float(np.mean(np.abs(env.d.actuator_force[env.act]))))
        if tr: break
    ok = all(stood[-_sec(0.5):]); i = len(stood)
    if ok:
        while i > 0 and stood[i - 1]: i -= 1
    zz = env.d.xmat[1].reshape(3, 3)[2, 2]
    return dict(fell=not ok, ok=ok, t_stand=(i if ok else None), tilt=float(np.degrees(np.arccos(np.clip(zz, -1, 1)))), z=float(env.d.qpos[2]), torque=float(np.mean(tq)))


def _episode(job):
    if _G['task'].startswith('getup'): return _episode_getup(job)
    seed, force, direc, nsteps = job
    walk = _G['task'] in ('walk', 'walk_ref', 'walk_lib')
    env = _env(seed)
    if _G['task'] == 'walk': env.cmd_fixed = (0.75 * E.CFG['cmd_vx'], 0.0, 0.0)
    if _G['task'] == 'walk_lib': env.cmd_fixed = (float(env.nominal[0]), 0.0, 0.0)   # the nominal forward command selects the forward reference
    o, _ = env.reset(seed=seed)
    t_push, T = (_sec(6.0), _sec(14.0)) if walk else (_sec(2.0), _sec(8.0))          # push at 6 s (walk) / 2 s (stand); the run ends 8 s later
    if force <= 0: T = _sec(20.0) if walk else _sec(10.0)
    vec = np.array(DIRS[direc], float) * force
    tilts, tq, fell = [], [], False; p0 = None; stepped = 0
    for t in range(T):
        if t == t_push: p0 = env.d.qpos[:2].copy()
        if force > 0 and t == t_push: _push(env, vec, nsteps)
        a = _G['model'].predict(o, deterministic=True)[0] if 'model' in _G else np.zeros(20)
        o, _, te, tr, _ = env.step(a)
        if p0 is not None and t < t_push + E.RECOVER_STEPS: stepped += env.single > 0      # control steps with a foot in the air during the recovery window
        zz = env.d.xmat[1].reshape(3, 3)[2, 2]; tilts.append(np.degrees(np.arccos(np.clip(zz, -1, 1))))
        tq.append(float(np.mean(np.abs(env.d.actuator_force[env.act]))))
        if te: fell = True; break
        if tr: break
    return dict(fell=fell, disp=(float(np.hypot(*(env.d.qpos[:2] - p0))) if p0 is not None else 0.0), steps=int(stepped), x=float(env.d.qpos[0]), y=float(env.d.qpos[1]), tilt_mean=float(np.mean(tilts)), tilt_max=float(np.max(tilts)), torque=float(np.mean(tq)))


def _episode_seq(seed):
    """walk_lib: the command sequence E.LIB_SEQ, one entry per 8 s (every segment is an entry switch, the case the single-command run never tests).  Per segment: speed along the commanded
    direction / nominal speed (heading frame at the segment start); a fall ends the episode, the missed segments count 0."""
    env = _env(seed); nm = env.nominal; env.cmd_seq = [E.lib_cmd(E.LIB_NAMES.index(n), nm) for n in E.LIB_SEQ]; nseg = len(E.LIB_SEQ); env.EP = nseg * E.LIB_CMD_EVERY
    o, _ = env.reset(seed=seed); P = []; fell = False; rt = []
    def pose():
        R = env.d.xmat[1].reshape(3, 3); return env.d.qpos[0], env.d.qpos[1], float(np.arctan2(R[1, 0], R[0, 0]))
    for t in range(env.EP):
        if t % E.LIB_CMD_EVERY == 0: P.append(pose())
        a = _G['model'].predict(o, deterministic=True)[0] if 'model' in _G else np.zeros(20)
        o, _, te, tr, _ = env.step(a)
        if te: fell = True; break
        if tr: break
    steps = t + 1; P.append(pose()); yaw = np.unwrap([p[2] for p in P]); acc = []; Ts = E.LIB_CMD_EVERY * E.CTRL_DT
    for i, name in enumerate(E.LIB_SEQ):
        if (i + 1) * E.LIB_CMD_EVERY > steps - (1 if fell else 0) or name == 'stand': acc.append(None if name == 'stand' else 0.0); rt.append(None); continue   # not reached = 0; stand has no speed target
        dx, dy = P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]; c, s = np.cos(yaw[i]), np.sin(yaw[i]); fwd, lat, w = (c * dx + s * dy) / Ts, (-s * dx + c * dy) / Ts, (yaw[i + 1] - yaw[i]) / Ts
        vr = env.lib[E.LIB_NAMES.index(name)]['v_ref']   # speed of the official action of this entry (NOT the symmetric nominal command: turn right is 0.16 rad/s officially, nominal 0.29)
        ratio = {'fwd': fwd / vr, 'back': -fwd / vr, 'left': lat / vr, 'right': -lat / vr, 'turnl': w / vr, 'turnr': -w / vr}[name]
        rt.append(float(ratio)); acc.append(float(1.0 - min(1.0, abs(ratio - 1.0))))   # 1 = nominal speed, 0 = standing still / twice as fast / the wrong way
    return dict(fell=fell, steps=steps, total=env.EP, seg=acc, ratio=rt)


def evaluate(model, task, ref, seeds=8, push_seeds=3, forces=FORCES, push_steps=5, workers=None, seq_seeds=6):
    from multiprocessing import Pool
    jobs_clean = [(1000 + s, 0, 0, 0) for s in range(seeds)]
    jobs_push = [(2000 + s, F, d, push_steps) for F in forces for s in range(push_seeds) for d in range(4)]
    with Pool(workers or os.cpu_count(), initializer=_init, initargs=(model, task, ref)) as P:
        C = P.map(_episode, jobs_clean); R = P.map(_episode, jobs_push)
        S = P.map(_episode_seq, [3000 + s for s in range(seq_seeds)]) if task == 'walk_lib' and seq_seeds > 0 else None
    per = len(R) // len(forces)
    surv = [float(np.mean([not r['fell'] for r in R[i * per:(i + 1) * per]])) for i in range(len(forces))]
    push = dict(forces=list(forces), steps=push_steps, survive=surv, mean=float(np.mean(surv)), f50=f50(forces, surv))
    if not task.startswith('getup'):   # what the robot does after the push: how far the body ends up from where it was pushed (m, final minus at push) and how many control steps (CTRL_DT) of the 1.6 s after it had a foot in the air
        push['disp'] = [float(np.mean([r['disp'] for r in R[i * per:(i + 1) * per]])) for i in range(len(forces))]
        push['stepped'] = [float(np.mean([r['steps'] for r in R[i * per:(i + 1) * per]])) for i in range(len(forces))]
    if task.startswith('getup'):
        ts = [c['t_stand'] * E.CTRL_DT for c in C if c['ok']]
        clean = dict(n=len(C), survive=float(np.mean([c['ok'] for c in C])), x_mean=0.0, x_std=0.0, y_abs=0.0, tilt_mean=float(np.mean([c['tilt'] for c in C])),
                     tilt_max=float(np.max([c['tilt'] for c in C])), torque=float(np.mean([c['torque'] for c in C])), z_final=float(np.mean([c['z'] for c in C])),
                     stand_time=(float(np.mean(ts)) if ts else None))
        return dict(task=task, clean=clean, push=push)
    clean = dict(n=len(C), survive=float(np.mean([not c['fell'] for c in C])), x_mean=float(np.mean([c['x'] for c in C])), x_std=float(np.std([c['x'] for c in C])),
                 y_abs=float(np.mean([abs(c['y']) for c in C])), tilt_mean=float(np.mean([c['tilt_mean'] for c in C])), tilt_max=float(np.max([c['tilt_max'] for c in C])),
                 torque=float(np.mean([c['torque'] for c in C])))
    if task == 'walk': clean['x_target'] = 0.75 * E.CFG['cmd_vx'] * E.EP_WALK * E.CTRL_DT
    if task == 'walk_lib': clean['x_target'] = 0.75 * float(E.load_lib(ref or os.path.join(E.PKG, 'rl', 'ref', E.REF_DEFAULT['walk_lib']))[1][0]) * E.EP_WALK * E.CTRL_DT
    out = dict(task=task, clean=clean, push=push)
    if S:
        mv = [i for i, n in enumerate(E.LIB_SEQ) if n != 'stand']; seg = [float(np.mean([s['seg'][i] for s in S])) for i in mv]
        rat = [float(np.mean([s['ratio'][i] for s in S if s['ratio'][i] is not None] or [0.0])) for i in mv]   # speed / official action per segment (1 = the official speed; > 1.4 = over the speed limit of w_cap)
        out['seq'] = dict(n=len(S), segments=[E.LIB_SEQ[i] for i in mv], seg_speed=seg, seg_ratio=rat, speed=float(np.mean(seg)), survive_full=float(np.mean([not s['fell'] for s in S])),
                          survive_frac=float(np.mean([s['steps'] / s['total'] for s in S])))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model'); ap.add_argument('--baseline', action='store_true', help='zero action instead of a model')
    ap.add_argument('--task', default='walk_lib', choices=list(E.TASKS));   # 'walk' stays evaluable (old policies)
    ap.add_argument('--ref', default=None, help='reference json (default: rl/ref/ of the task)')
    ap.add_argument('--out', required=True); ap.add_argument('--base-json', help='baseline eval json (for the score); default constants')
    ap.add_argument('--seeds', type=int, default=8); ap.add_argument('--push-seeds', type=int, default=3); ap.add_argument('--push-steps', type=int, default=5)
    ap.add_argument('--forces', default=','.join(map(str, FORCES))); ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--seq-seeds', type=int, default=6, help='walk_lib: episodes of the command sequence (0 = skip)')
    a = ap.parse_args()
    if not a.model and not a.baseline: ap.error('give --model or --baseline')
    t0 = time.time()
    m = evaluate(None if a.baseline else a.model, a.task, a.ref, a.seeds, a.push_seeds, [float(x) for x in a.forces.split(',')], a.push_steps, a.workers, a.seq_seeds)
    base = json.load(open(a.base_json)) if a.base_json and os.path.exists(a.base_json) else None
    m['score'] = score(m, base if not a.baseline else m); m['seconds'] = round(time.time() - t0, 1)
    if base and not a.baseline and a.task in ('walk_lib', 'walk_ref'): m['baseline_score'] = score(base, base); m['beats_baseline'] = bool(m['score'] > m['baseline_score'])   # residual tasks: the zero-residual reference is the bar
    json.dump(m, open(a.out, 'w'), indent=1)
    c, p = m['clean'], m['push']
    if 'z_final' in c: print(f"[eval] score {m['score']:.3f} | get-up success {c['survive']:.2f} stand time {c['stand_time']} s final tilt {c['tilt_mean']:.1f} deg z {c['z_final']:.3f} | after-standing push {p['steps']}x0.02s survive {['%.0f%%' % (100 * v) for v in p['survive']]} @ {p['forces']} N | {m['seconds']}s", flush=True); sys.exit(0)
    if 'seq' in m: q = m['seq']; print(f"[eval] command sequence {'>'.join(E.LIB_SEQ)}: whole sequence survived {100 * q['survive_full']:.0f}% ({100 * q['survive_frac']:.0f}% of the steps), speed accuracy {q['speed']:.2f} per segment {dict(zip(q['segments'], [round(v, 2) for v in q['seg_speed']]))}, speed / official action {dict(zip(q['segments'], [round(v, 2) for v in q.get('seg_ratio', [])]))}")
    if 'beats_baseline' in m: print(f"[eval] zero-residual baseline {m['baseline_score']:.3f}: this policy {'BEATS' if m['beats_baseline'] else 'does NOT beat'} it")
    print(f"[eval] score {m['score']:.3f} | clean survive {c['survive']:.2f} x {c['x_mean']:.3f} m |y| {c['y_abs']:.3f} tilt {c['tilt_mean']:.1f}/{c['tilt_max']:.0f} deg torque {c['torque']:.3f}"
          f" | push {p['steps']}x0.02s survive {['%.0f%%' % (100 * v) for v in p['survive']]} @ {p['forces']} N, f50 {p['f50']:.1f} N | moved {['%.2f' % v for v in p.get('disp', [])]} m, stepping steps {['%.1f' % v for v in p.get('stepped', [])]} | {m['seconds']}s", flush=True)
