"""PPO training for Alpha2Env on CPU (GitHub Actions). Saves checkpoints + policy.onnx.
  python rl/train.py --minutes 300 --out rl/out [--resume rl/out/model.zip]"""
import argparse, os, time, json, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
import alpha2_env as E
from policy_nets import Alpha2Policy, POLICY_KWARGS   # fixed obs scale + tanh action mean (see policy_nets.py)
from alpha2_env import CFG, make_env, REF_DEFAULT, TASKS, OBS_DIM, OBS_LAYOUT, CTRL_DT, GAIT_PERIOD, MOVE_OVERLAP, MAX_SPEED_DPS

RESIDUAL = ('walk_lib', 'walk_ref')   # a stable reference does most of the work: small exploration noise (std 0.05 instead of 0.37 - noise 0.37 made the zero-residual reference fall 5 of 5 times) + the w_res penalty


def quick_eval(model, ev, eps, seed0=900):
    """deterministic return of the policy on the TRAINING distribution (random commands / sensors / pushes), same seeds every time -> paired comparison between checkpoints"""
    R, F, N = [], 0, []
    for i in range(eps):
        o, _ = ev.reset(seed=seed0 + i); tot, n = 0.0, 0
        while True:
            o, r, te, tr, _ = ev.step(model.predict(o, deterministic=True)[0]); tot += r; n += 1
            if te or tr: break
        R.append(tot); F += bool(te); N.append(n)
    return float(np.mean(R)), F, float(np.mean(N))


class Budget(BaseCallback):   # stop + checkpoint when the wall-clock budget is used up; learning curve; push curriculum; best-checkpoint selection (residual tasks)
    def __init__(self, minutes, out, every=600, curve=None, curve_every=10, env=None, warmup=0.0, ramp=0.0, push_prob=0.0, ev=None, eval_every=0.0, eval_eps=24):
        super().__init__(); now = time.time(); self.end = now + minutes * 60; self.env, self.push_prob = env, push_prob
        # push curriculum: no pushes for `warmup` min, then push_prob grows linearly to its final value over `ramp` min (a sudden start of the pushes dropped the return of walk_lib from 188 to 60)
        self.p_t0, self.p_t1, self.last_pp, self.pushing = now + warmup * 60, now + (warmup + ramp) * 60, 0.0, warmup > 0 or ramp > 0
        if self.pushing: env.env_method('set_cfg', push_prob=0.0); print('push curriculum: no pushes for %.1f min, then a linear ramp to push_prob %.2f over %.1f min' % (warmup, push_prob, ramp), flush=True)
        self.ev, self.eval_every, self.eval_eps, self.hist, self.best, self.last_eval = ev, eval_every * 60, eval_eps, [], None, now
        self.out, self.every, self.last = out, every, now
        self.curve, self.curve_every, self.it = curve if curve is not None else [], curve_every, 0
        self.t0, self.s0 = time.time(), (self.curve[-1]['s'] if self.curve else 0)    # training seconds continue across resumed runs
    def run_eval(self, tag):   # evaluate; keep the best checkpoint (best.zip) - the policy at the END of a PPO run is often worse than an earlier one
        ret, falls, ln = quick_eval(self.model, self.ev, self.eval_eps)
        rec = dict(min=round(self.s0 / 60 + (time.time() - self.t0) / 60, 1), steps=int(self.num_timesteps), ret=round(ret, 1), falls=falls, len=round(ln, 1), tag=tag); self.hist.append(rec)
        better = self.best is None or ret > self.best['ret']
        if better: self.best = rec; self.model.save(os.path.join(self.out, 'best'))
        print('[eval] %-7s %5.1f min %9d steps: return %.1f, falls %d/%d, len %.1f%s' % (tag, rec['min'], rec['steps'], ret, falls, self.eval_eps, ln, '   <- best so far' if better else ''), flush=True)
        self.last_eval = time.time()
    def finish_pushes(self):   # stopped inside the curriculum: restore (DummyVecEnv shares the process with the final evaluation)
        if self.pushing: self.env.env_method('set_cfg', push_prob=self.push_prob); self.pushing = False
    def _on_training_start(self):
        if self.ev is not None: self.run_eval('initial')   # the policy we start from (zero residual-like for a new run) is the bar
    def _on_rollout_end(self):   # every PPO iteration (n_envs * n_steps env steps)
        self.it += 1
        buf = self.model.ep_info_buffer
        if self.it % self.curve_every == 0 and len(buf) > 0:
            self.curve.append(dict(t=int(self.num_timesteps), s=int(self.s0 + time.time() - self.t0),
                                   len=round(float(np.mean([e['l'] for e in buf])), 1), rew=round(float(np.mean([e['r'] for e in buf])), 2)))
    def save_curve(self): json.dump(self.curve, open(os.path.join(self.out, 'curve.json'), 'w'), separators=(',', ':'))
    def _on_step(self):
        now = time.time()
        if self.pushing:
            if now >= self.p_t1: self.env.env_method('set_cfg', push_prob=self.push_prob); self.pushing = False; print('push curriculum over: push_prob = %.2f' % self.push_prob, flush=True)
            elif now > self.p_t0 and now - self.last_pp > 30: self.env.env_method('set_cfg', push_prob=self.push_prob * (now - self.p_t0) / (self.p_t1 - self.p_t0)); self.last_pp = now
        if self.ev is not None and self.eval_every > 0 and now - self.last_eval > self.eval_every and now < self.end: self.run_eval('periodic')
        if time.time() - self.last > self.every:
            self.model.save(os.path.join(self.out, 'model')); self.save_curve(); self.last = time.time()
            print(f'[ckpt] {self.num_timesteps} steps', flush=True)
        return time.time() < self.end

def export_onnx(model, path, nobs=OBS_DIM, scale=0.3, mask=None):
    """obs (1, 74) -> action (clamped to -1..1; feed it back into obs[20:40]) and delta (= scale * action in rad).  The web player applies for every
    task  ctrl = q_default + obs[48:68] + delta  so it needs no task-specific constants.
    The fixed obs scale of policy_nets.ScaledExtractor is part of the graph (the player still feeds the RAW observation).  `mask` (the locked joints of stand / walk)
    multiplies BOTH outputs, so the player never moves a locked joint and obs[20:40] (previous action) stays what it was in training."""
    mask = torch.ones(20) if mask is None else torch.as_tensor(np.asarray(mask, np.float32))
    pol = model.policy.eval().cpu()
    class Actor(torch.nn.Module):
        def __init__(s): super().__init__(); s.p = pol
        def forward(s, obs):
            f = s.p.mlp_extractor.forward_actor(s.p.extract_features(obs, s.p.pi_features_extractor)); a = torch.clamp(s.p.action_net(f), -1, 1) * mask; return a, a * scale
    torch.onnx.export(Actor(), torch.zeros(1, nobs), path, input_names=['obs'], output_names=['action', 'delta'],
                      dynamic_axes={'obs': {0: 'batch'}, 'action': {0: 'batch'}, 'delta': {0: 'batch'}}, opset_version=17, dynamo=False)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--minutes', type=float, default=20); ap.add_argument('--push-warmup', type=float, default=-1.0, help='minutes without pushes at the start of a NEW training (default: 30 for walk_lib / walk_ref, else 0)'); ap.add_argument('--push-ramp', type=float, default=-1.0, help='minutes over which push_prob then grows linearly to its final value (default: 60 for walk_lib / walk_ref, else 0)'); ap.add_argument('--eval-every', type=float, default=-1.0, help='minutes between checkpoint evaluations; the best checkpoint is exported (default: 30 for walk_lib / walk_ref, else 0 = off)'); ap.add_argument('--eval-eps', type=int, default=24); ap.add_argument('--out', default='rl/out')
    ap.add_argument('--task', default='stand', choices=[t for t in TASKS if t != 'walk'], help='the velocity walk from scratch (task walk) was removed: 4 trainings, all scored 0 - use walk_lib'); ap.add_argument('--ref', default=None, help='reference json (default: rl/ref/ of the task)')
    ap.add_argument('--resume', default=''); ap.add_argument('--envs', type=int, default=os.cpu_count() or 2); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1); print('env cfg:', CFG, flush=True)
    if a.task in REF_DEFAULT and not a.ref: a.ref = os.path.join(E.PKG, 'rl', 'ref', REF_DEFAULT[a.task])
    getup = a.task.startswith('getup')
    if a.task == 'walk_lib' and not a.ref: a.ref = os.path.join(E.PKG, 'rl', 'ref', E.REF_DEFAULT['walk_lib'])   # the library is copied to ref.json (the players select entries from it)
    mk = lambda i: (lambda: make_env(a.task, ref=a.ref, seed=a.seed * 1000 + i))
    env = VecMonitor((SubprocVecEnv if a.envs > 1 else DummyVecEnv)([mk(i) for i in range(a.envs)]))   # VecMonitor -> rollout/ep_len_mean, ep_rew_mean in the log + learning curve (SB3 does not add it to a VecEnv by itself)
    curve = []
    model = None
    if a.resume and os.path.exists(a.resume):
        try:
            model = PPO.load(a.resume, env=env); print('resumed', a.resume)
            if not isinstance(model.policy, Alpha2Policy): raise ValueError('checkpoint of the old unscaled / unbounded network (before policy_nets.py)')
        except Exception as ex:   # e.g. a checkpoint of the old 43 / 65-dim, 20 ms layout: its observation space does not match -> start from scratch
            print('WARNING: cannot resume %s (%s: %s) - starting a new training' % (a.resume, type(ex).__name__, str(ex).splitlines()[0] if str(ex) else ''), flush=True); model = None
    if model is not None:
        model.ent_coef, model.target_kl = 0.002, (0.02 if a.task in RESIDUAL else 0.03)   # old checkpoints were trained without entropy; keep exploring on resume
        try: curve = [c for c in json.load(open(os.path.join(a.out, 'curve.json'))) if c['t'] <= model.num_timesteps]   # keep the earlier part of the curve
        except (OSError, ValueError, KeyError, TypeError): curve = []
    else:   # residual tasks fine-tune around a good reference: smaller, steadier updates (the first runs with lr 3e-4 / 1024 samples degraded the policy as soon as the pushes started)
        hp = dict(n_steps=512, batch_size=512, n_epochs=5, learning_rate=1e-4, clip_range=0.1, target_kl=0.02) if a.task in RESIDUAL else dict(n_steps=256, batch_size=1024, learning_rate=3e-4, target_kl=0.03)
        model = PPO(Alpha2Policy, env, gamma=0.99, ent_coef=0.002, seed=a.seed, verbose=1, policy_kwargs=dict(POLICY_KWARGS, log_std_init=-3.0 if a.task in RESIDUAL else POLICY_KWARGS['log_std_init']), **hp)
    warm = a.push_warmup if a.push_warmup >= 0 else (30.0 if a.task in RESIDUAL else 0.0)   # default: 30 min without pushes for the residual tasks
    ramp = a.push_ramp if a.push_ramp >= 0 else (60.0 if a.task in RESIDUAL else 0.0); eval_every = a.eval_every if a.eval_every >= 0 else (30.0 if a.task in RESIDUAL else 0.0)
    if model.num_timesteps > 0: warm = ramp = 0.0   # a resumed training already knows how to stand
    qev = make_env(a.task, ref=a.ref, seed=4242) if eval_every > 0 else None   # evaluation environment of the checkpoint selection: final push_prob always (set_cfg is per environment)
    cb = Budget(a.minutes, a.out, curve=curve, env=env, warmup=warm, ramp=ramp, push_prob=CFG['push_prob'], ev=qev, eval_every=eval_every, eval_eps=a.eval_eps)
    model.learn(total_timesteps=10**10, callback=cb, reset_num_timesteps=False, log_interval=10)
    cb.finish_pushes()
    sel = 'last'
    if qev is not None:   # checkpoint selection: evaluate the final policy too, export the best one (best.zip); if nothing beat the starting policy that is what is exported
        cb.run_eval('final')
        if cb.best is not cb.hist[-1]: model = PPO.load(os.path.join(a.out, 'best.zip'), env=env); sel = cb.best['tag']; print('exporting the BEST checkpoint (%s, %.1f min, return %.1f) instead of the last one (return %.1f)' % (cb.best['tag'], cb.best['min'], cb.best['ret'], cb.hist[-1]['ret']), flush=True)
        else: sel = 'final'
        if sel == 'initial': print('WARNING: training did not improve on the policy it started from', flush=True)
    model.save(os.path.join(a.out, 'model')); cb.save_curve(); export_onnx(model, os.path.join(a.out, 'policy.onnx'), env.observation_space.shape[0], env.get_attr('SCALE')[0], env.get_attr('MASK')[0])
    if a.ref: import shutil; shutil.copy(a.ref, os.path.join(a.out, 'ref.json'))   # the web player needs the same reference
    ev = make_env(a.task, ref=a.ref); L = []; X = []; S = []; EPMAX = ev.EP; extra = {}
    if a.task in ('walk', 'walk_lib'):   # velocity walk: hold each command for one episode, report survival and velocity tracking error (heading frame)
        vx, vy, wz = tuple(float(x) for x in ev.nominal) if a.task == 'walk_lib' else (CFG['cmd_vx'], CFG['cmd_vy'], CFG['cmd_wz'])   # walk_lib: the nominal speeds of the reference library
        cmds = [(vx, 0, 0), (-vx, 0, 0), (0, vy, 0), (0, -vy, 0), (0, 0, wz), (0, 0, -wz), (0, 0, 0)]; rows = []
        for ci, c in enumerate(cmds):
            ev.cmd_fixed = c; o, _ = ev.reset(seed=ci); n = 0; el, ea = [], []
            while True:
                o, r, te, tr, _ = ev.step(model.predict(o, deterministic=True)[0]); n += 1
                if n > int(round(2.0 / CTRL_DT)): el.append(float(np.hypot(c[0] - ev.vb[0], c[1] - ev.vb[1]))); ea.append(abs(c[2] - ev.wz))   # skip the first 2 s (start-up)
                if te or tr: break
            L.append(n); X.append(ev.d.qpos[0]); rows.append(dict(cmd=list(c), len=n, lin_err=round(float(np.mean(el)) if el else 0, 4), ang_err=round(float(np.mean(ea)) if ea else 0, 3), x=round(float(ev.d.qpos[0]), 3), y=round(float(ev.d.qpos[1]), 3)))
            print('  cmd (vx %+.2f vy %+.2f wz %+.2f): len %d/%d  lin err %.3f m/s  ang err %.3f rad/s  moved x %+.3f y %+.3f' % (*c, n, EPMAX, rows[-1]['lin_err'], rows[-1]['ang_err'], rows[-1]['x'], rows[-1]['y']), flush=True)
        extra['velocity_eval'] = rows; ev.cmd_fixed = None
    else:
        for ep in range(10):
            o, _ = ev.reset(seed=ep); n = 0
            while True:
                o, r, te, tr, _ = ev.step(model.predict(o, deterministic=True)[0]); n += 1
                if te or tr: break
            L.append(n); X.append(ev.d.qpos[0]); S.append(ev.standing() if getup else None)
    if a.task == 'walk_ref':   # baseline: zero residual = replay the reference open loop
        B = []; Bx = []
        for ep in range(10):
            ev.reset(seed=ep); n = 0
            while True:
                _, r, te, tr, _ = ev.step(np.zeros(20)); n += 1
                if te or tr: break
            B.append(n); Bx.append(ev.d.qpos[0])
        print('baseline (zero residual) episode length:', B, 'mean', np.mean(B), '| final x [m]:', np.round(Bx, 2).tolist())
    if getup:   # success = standing at the end of the episode; baseline = replay of the official action (zero residual)
        BS = []
        for ep in range(10): ev.reset(seed=ep); [ev.step(np.zeros(20)) for _ in range(ev.EP)]; BS.append(ev.standing())
        print('get-up success (standing at the end): policy %d/10, official-action replay %d/10' % (sum(S), sum(BS)))
    print('eval episode length (max %d = never fell):' % EPMAX, L, 'mean', np.mean(L), '| final x [m]:', np.round(X, 2).tolist())
    meta = dict(task=a.task, seed=a.seed, cfg=CFG, timesteps=int(model.num_timesteps), eval_max_len=EPMAX,
                eval_lens=[int(x) for x in L], eval_mean_len=float(np.mean(L)), eval_final_x=[round(float(x), 3) for x in X],
                ctrl_dt=CTRL_DT, gait_period=float(getattr(ev, 'GAIT_PERIOD', GAIT_PERIOD)), default_pose='zero', plant=dict(version=2, move_overlap=MOVE_OVERLAP, max_speed_dps=MAX_SPEED_DPS, quantize_deg=1, obs_q='commanded'), obs_dim=OBS_DIM, obs_layout=OBS_LAYOUT, net='scaled-tanh-v1', push_warmup_min=warm, act_mask=[float(x) for x in ev.MASK], act_scale=float(ev.SCALE), **extra)
    if a.task == 'walk_ref': meta['baseline_mean_len'] = float(np.mean(B))
    if cb.hist: meta.update(ckpt_evals=cb.hist, ckpt_selected=sel, ckpt_best=cb.best, push_ramp_min=ramp)
    if getup: meta.update(success=float(np.mean(S)), baseline_success=float(np.mean(BS)))
    if getup:   # the lying side comes from the task; the reference may be either official stand-up action (rl/ref/frontstand.json | backstand.json | your own)
        rj = json.load(open(a.ref)); meta['ref_source'] = rj.get('source', ''); side = a.task[6:]
        if rj.get('getup') and rj['getup'] != side: meta['ref_cross'] = 'task %s lies on the %s but the reference is the %s stand-up: zero-residual replay does not stand (rl/test_getup.py), the residual policy has to learn the difference' % (a.task, side, rj['getup'])
        if 'FrontStand' in meta['ref_source']: meta['warning'] = 'reference = official FrontStand, which README records as falling on the real robot: simulator success does not by itself prove it on the robot'
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)   # picked up by .github/workflows/train.yml -> policies branch
