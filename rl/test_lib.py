"""walk_lib (command-selected reference library) tests:  python rl/test_lib.py"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpha2_env as E

ents, nom = E.load_lib(os.path.join(E.PKG, 'rl', 'ref', 'lib.json')); R = json.load(open(os.path.join(E.PKG, 'rl', 'ref', 'lib.json')))
assert [e['name'] if e else 'stand' for e in ents] == list(E.LIB_NAMES) and len(nom) == 3 and (nom > 0).all()
assert R['blend'] == E.LIB_BLEND and R['deadband'] == E.LIB_DEADBAND   # the web players read both from the file
for e in ents[1:]:   # every entry starts at the stance and has a CLOSED loop window (same pose and velocity at both ends) -> the loop wraps without a jump
    q = e['q']; a, b = e['loop']; assert np.abs(q[b] - q[a]).max() < 1e-9 and np.abs((q[b + 1] - q[b]) - (q[a + 1] - q[a])).max() < 1e-9 if b + 1 < len(q) else True, e['name']
    assert np.abs(q[0] - ents[1]['q'][0]).max() < 1e-9, e['name'] + ' does not start at the common stance'
print('library: 6 entries, closed loops, common start stance ok; nominal speeds', nom.round(4).tolist())

# selection: dominant axis, dead band, signs
n = nom; S = E.lib_select
assert S((0, 0, 0), n) == 0 and S((0.4 * n[0], 0, 0), n) == 0 and S((n[0], 0, 0), n) == 1 and S((-n[0], 0, 0), n) == 2 and S((0, n[1], 0), n) == 3 and S((0, -n[1], 0), n) == 4
assert S((0, 0, n[2]), n) == 5 and S((0, 0, -n[2]), n) == 6 and S((n[0], 0.6 * n[1], 0), n) == 1 and S((0.6 * n[0], n[1], 0), n) == 3 and S((n[0], 0, -2 * n[2]), n) == 6
print('selection ok')

env = E.make_env('walk_lib', randomize=False, push=False, seed=0); env.cmd_fixed = (0, 0, 0); o, _ = env.reset(seed=0)
assert env.entry == 0 and np.allclose(env.target(0), env.q0) and o.shape == (74,) and np.all(o[46:48] == 0)
for _ in range(3): env.step(np.zeros(20))
# a command switches the entry at once: target = the commanded pose, then a linear blend into the new reference over LIB_BLEND steps, which starts at ITS frame 0
env.cmd_fixed = (n[0], 0, 0); env._new_cmd(); cur = np.radians(env.cur).copy(); env._select(); t0 = env.t
assert env.entry == 1 and env.k0 == t0 and np.allclose(env.target(t0), cur)
for j in range(E.LIB_BLEND + 1):
    w = min(1.0, j / E.LIB_BLEND); assert np.allclose(env.target(t0 + j), cur * (1 - w) + E.ref_at(ents[1]['q'], 0.02, ents[1]['loop'], j) * w)
assert env.sel_pre[0] == 0
print('switch + blend ok')
# the same command again does not restart the entry
k0 = env.k0; env.step(np.zeros(20)); env._select(); assert env.k0 == k0
# locked joints (head, hands) follow the reference exactly: the mask removes the residual, in the env and in the exported ONNX
a = np.ones(20); _, ctrl = env._apply(a); base = env.target(env.t); assert np.allclose(ctrl[E.MASK_LOCKED == 0], env.cmd_of(base)[E.MASK_LOCKED == 0])
# each entry: open-loop replay survives and moves the body in the direction of its name
for i, name in enumerate(E.LIB_NAMES[1:], 1):
    u = np.zeros(3); u[(i - 1) // 2] = (1.0 if (i - 1) % 2 == 0 else -1.0) * nom[(i - 1) // 2]; env.cmd_fixed = tuple(u); env.reset(seed=1); x0 = env.d.qpos[:2].copy(); y0 = None
    for t in range(int(round(12 / E.CTRL_DT))):
        _, _, te, tr, _ = env.step(np.zeros(20)); assert not te, name + ' fell in the open-loop replay'
    R_ = env.d.xmat[1].reshape(3, 3); yaw = np.arctan2(R_[1, 0], R_[0, 0]); d = env.d.qpos[:2] - x0; fwd = d[0] * np.cos(yaw) + d[1] * np.sin(yaw)
    if name == 'fwd': assert fwd > 0.02, fwd
    if name == 'back': assert fwd < -0.02, fwd
    if name == 'left': assert d[1] > 0.02, d
    if name == 'right': assert d[1] < -0.02, d
print('entries survive 12 s open loop and move as named ok')

# --- reward shaping after the first training: residual penalty, narrow velocity reward, set_cfg
env.cmd_fixed = (n[0], 0, 0); env.reset(seed=2); E.CFG['w_res'] = 0.0; r0 = [env.step(np.zeros(20))[1] for _ in range(3)]
env.reset(seed=2); E.CFG['w_res'] = 0.5; r1 = [env.step(np.ones(20))[1] for _ in range(3)]; E.CFG['w_res'] = E._DEF['w_res']
assert E.CFG['w_res'] == E._DEF['w_res'] and np.mean(r1) < np.mean(r0) - 3.0, (r0, r1)   # sum(a^2) over the 16 free joints x 0.5 = 8 per step
assert env.set_cfg(push_prob=5.0) == {'push_prob': 1.0} and env.pp == 1.0 and E.CFG['push_prob'] == E._DEF['push_prob']   # clamped; per environment, the global CFG stays
assert env.set_cfg(w_res=9.0) == {'w_res': 1.0}; E.CFG['w_res'] = E._DEF['w_res']; assert env.set_cfg(push_prob=None) == {'push_prob': E._DEF['push_prob']} and env.pp is None
# standing still must NOT earn the velocity reward of a walking command (it used to earn ~77% of it)
sg = env.SIG * env.nominal; assert np.exp(-(n[0] / sg[0]) ** 2) < 0.2 and np.exp(-(n[2] / sg[2]) ** 2) < 0.2
print('residual penalty, set_cfg, velocity reward width ok')

# --- command sequence (evaluation) + velocity reward weight
seq = [E.lib_cmd(E.LIB_NAMES.index(x), n) for x in E.LIB_SEQ]; env.cmd_fixed = None; env.cmd_seq = seq; env.reset(seed=0); assert np.allclose(env.cmd, seq[0]) and env.entry == 1
for i in range(1, len(seq)):   # entry after each LIB_CMD_EVERY steps follows the sequence
    env.t = i * E.LIB_CMD_EVERY - 1; env.step(np.zeros(20)); assert np.allclose(env.cmd, seq[i]) and env.entry == E.lib_select(seq[i], n), i
assert [E.lib_select(c, n) for c in seq] == [E.LIB_NAMES.index(x) for x in E.LIB_SEQ] and sorted(E.LIB_SEQ) == sorted(E.LIB_NAMES)
env.cmd_seq = None; env.cmd_fixed = (n[0], 0, 0)
E.CFG['w_vel'] = 0.0; env.reset(seed=4); ra = [env.step(np.zeros(20))[1] for _ in range(30)]; E.CFG['w_vel'] = 4.0; env.reset(seed=4); rb = [env.step(np.zeros(20))[1] for _ in range(30)]; E.CFG['w_vel'] = E._DEF['w_vel']
assert np.sum(rb) > np.sum(ra), 'w_vel scales the velocity reward'
# the sequence evaluation of rl/evaluate.py on the zero-residual baseline: runs, reports per segment accuracy in 0..1
import evaluate as EV
EV._init(None, 'walk_lib', None); q = EV._episode_seq(3000); assert q['total'] == len(E.LIB_SEQ) * E.LIB_CMD_EVERY and 0 < q['steps'] <= q['total'] and len(q['seg']) == len(E.LIB_SEQ)
assert q['seg'][E.LIB_SEQ.index('stand')] is None and all(0.0 <= v <= 1.0 for v in q['seg'] if v is not None), q
print('command sequence evaluation ok (baseline survived %d of %d steps)' % (q['steps'], q['total']))


# --- the velocity reward uses a smoothed velocity: after 60 steps of the zero-residual forward reference the average is near the nominal speed (one step alone is 1.3x its mean noisy)
env.cmd_fixed = (n[0], 0, 0); env.reset(seed=3)
for _ in range(60): env.step(np.zeros(20))
assert 0.6 * n[0] < env.vema[0] < 1.5 * n[0] and abs(env.vema[2]) < 0.1, env.vema
print('smoothed velocity reward ok (vema vx %.4f, nominal %.4f)' % (env.vema[0], n[0]))

# --- speed limit (w_cap): every entry knows the open-loop speed of its official action; the zero-residual reference is inside the limit, a faster body is penalised
assert all(e['v_ref'] > 0 for e in ents[1:]), [(e['name'], e['v_ref']) for e in ents[1:]]
tl = [e for e in ents if e and e['name'] == 'turnl'][0]; assert 0.3 < tl['v_ref'] < 0.6, tl['v_ref']   # official turn left ~0.43 rad/s
tr = [e for e in ents if e and e['name'] == 'turnr'][0]; assert 0.1 < tr['v_ref'] < 0.25, tr['v_ref']   # official turn right ~0.16 rad/s (NOT the symmetric nominal 0.29)
def ret(wcap, scale=1.0, k=40):
    nom0 = env.nominal.copy(); vr = [e['v_ref'] if e else 0 for e in env.lib]
    try:
        env.nominal = nom0 * scale
        for e in env.lib[1:]: e['v_ref'] *= scale
        E.CFG['w_cap'] = wcap; env.cmd_fixed = (n[0], 0, 0); env.reset(seed=4); out = [env.step(np.zeros(20))[1] for _ in range(k)]
    finally:
        env.nominal = nom0; E.CFG['w_cap'] = E._DEF['w_cap']
        for e, v in zip(env.lib, vr):
            if e: e['v_ref'] = v
    return float(np.sum(out))
assert abs(ret(5.0) - ret(0.0)) < 0.3, 'the official reference stays (almost) inside the limit'
assert ret(5.0, 0.1) < ret(0.0, 0.1) - 1.0, 'a body faster than the (here 10x lower) limit is penalised'
import evaluate as EV; assert EV.FORCES == [6, 8, 10, 12, 14]
print('speed limit (w_cap) + realistic push forces ok')
print('ALL WALK_LIB TESTS PASSED')
