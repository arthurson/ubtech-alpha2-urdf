"""Gymnasium envs for the UBTech Alpha 2 on mujoco/alpha2.xml (same physics model as the web player's Physics mode).
pip install mujoco gymnasium numpy

ONE observation layout for every task (OBS_DIM = 74, float32) - the web player builds the same vector whatever policy is loaded:
    [ 0:20] joint position - q_default (servo order 1..20, rad); q_default = the ZERO pose (all 0: standing, arms down), so this is the raw joint angle
    [20:40] previous action (normalised, -1..1)
    [40:43] gravity direction in the base frame = the normalised head-accelerometer reading (the robot's only inertial sensor, so there is
            no base angular / linear velocity in the observation)
    [43:46] velocity command (vx m/s forward, vy m/s left, wz rad/s counter-clockwise); zeros for tasks without a command
    [46:48] phase features: stand / walk = sin, cos of a free-running clock (period GAIT_PERIOD s); walk_ref = sin, cos of the loop of the
            reference (0, 0 during its start-up); get-up = (progress t/T <= 1, 1 once the reference is over)
    [48:68] base target - q_default  (zeros for stand / walk; reference - q_default for walk_ref / get-up)
    [68:71] accelerometer, the raw specific force in g (NOT normalised, base frame, sign like the gravity direction: upright and still = (0, 0, -1)); its length is
            1 g only at rest, so it carries the impacts / sway of walking that the normalised direction throws away
    [71:74] the same reading one control step (CTRL_DT) earlier: the change between the two is the tilt rate / jerk the policy otherwise cannot see
action (20, -1..1): ctrl = base target + SCALE * a   (base target = zero pose or the reference; clamped to the joint limits = actuator ctrl range)
    -> the exported ONNX has two outputs: 'action' (clamped a, goes back into obs[20:40]) and 'delta' (= SCALE * a in rad), so the
       player applies the same rule for every task:  ctrl = q_default + obs[48:68] + delta.

Control period CTRL_DT = 0.2 s by default (physics 0.002 s x DECIM 100) = the real robot's 200 ms stable floor (open-alpha2 PolicyManifest.MIN_PERIOD_MS);
must equal web/mj-sim.js + web/policy-sim.js (UNI.cdt / UNI.decim).  ALPHA2_CTRL_DT=0.1 / 0.05 / 0.02 trains a smoother policy (more decisions per gait
cycle); periods below 200 ms need fast=true (experimental) on the real robot, otherwise they run out-of-distribution at 200 ms.

SERVO / SENSOR MODEL (must equal open-alpha2 PolicyRunner, web/mj-sim.js and web/policy-sim.js - rl/dump_parity.py + web/tools/test-policy.mjs check it):
  * default pose q_default = the ZERO pose (all joints 0).  The robot runtime therefore uses the zero pose for every unified policy (manifest default_pose=zero), not
    the boot stance q_init.
  * commanded pose: the target q is rounded to whole servo degrees, clamped to the joint range and speed-limited to floor(MAX_SPEED_DPS * MOVE_MS) degrees per step
    relative to the previous COMMAND (PolicyRunner: qToServo + maxStepDeg).  obs[0:20] is this commanded pose (the real robot has no joint read-back: dead reckoning),
    NOT the simulated joint angle.
  * the servo moves linearly from where its set-point is to the new command over MOVE_MS = 1.05 x CTRL_DT (chest protocol: waypoint + move time), then holds; the
    MuJoCo position actuator tracks that set-point.  (The 202-action test in README.md found this to be the setting that matches the real robot best.)
  * accelerometer: a MuJoCo accelerometer sensor on the head (mujoco/alpha2.xml, site `accel` = URDF accel_link), sampled ONCE at the end of each control step
    (the runtime reads one Android accelerometer sample per step), turned into the base frame through the COMMANDED head angles (open-alpha2 Alpha2PolicyIo
    .accelBase); a reading with |a| outside 5-15 m/s^2 is invalid and the previous one is kept.
  * randomised per episode (randomize=True): servo zero error (+-3 deg per joint), per-joint kp, per-body mass, base centre of mass, command latency 0-50 ms with
    jitter, accelerometer mounting rotation (+-3 deg), bias and noise.
Tasks: stand | walk (velocity command: forward / back / left / right / turn, like Rhoban/mjlab_microban) | walk_ref (imitate the official forward walk) |
       getup_back | getup_front
"""
import os, re, json, math, numpy as np, mujoco, gymnasium as gym
from gymnasium import spaces
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
PHYS_DT = 0.002                                    # MuJoCo physics step
try: _CTRL = float(os.environ.get('ALPHA2_CTRL_DT', '0.2'))
except ValueError: _CTRL = 0.2
DECIM = int(round(min(0.5, max(0.02, _CTRL)) / PHYS_DT))   # 100 at 200 ms (default), 10 at 20 ms (50 Hz), ...
CTRL_DT = DECIM * PHYS_DT                          # snapped to whole physics steps
MOVE_OVERLAP, MAX_SPEED_DPS = 1.05, 300.0          # servo move time = 1.05 x period (PolicyManifest.moveOverlap); speed envelope (policy_tool pack caps it at 300 deg/s)
MOVE_MS = max(20, int(math.floor(CTRL_DT * 1000 * MOVE_OVERLAP + 0.5)))          # 210 ms at 200 ms (PolicyRunner: Math.round(period * moveOverlap))
MOVE_STEPS = int(math.floor(MOVE_MS / (PHYS_DT * 1000) + 0.5))                   # 105 physics steps at 200 ms (match JS Math.round, also for odd ms)
STEP_DEG_MAX = float(math.floor(MAX_SPEED_DPS * MOVE_MS / 1000.0))               # 63 deg at 200 ms: largest change of one servo per control step
SCALE_STAND, SCALE_WALK, SCALE_REF = 0.3, 0.5, 0.2   # rad per unit action (stand / velocity walk / residual around a reference)
GAIT_PERIOD = 1.0                                  # s, free-running clock of the stand task; WalkEnv uses the official 3.8 s walk loop (see below)
EP_STAND, EP_WALK = int(round(10 / CTRL_DT)), int(round(20 / CTRL_DT))   # 10 s / 20 s episodes, whatever the control period
CMD_EVERY = int(round(4 / CTRL_DT))                # new velocity command every 4 s
PUSH_EVERY = int(round(2 / CTRL_DT))               # a push is possible every 2 s
RECOVER_STEPS = int(round(1.6 / CTRL_DT))          # 1.6 s after a push the robot may step to catch itself
FALL_Z, FALL_TILT = 0.15, np.radians(40)           # same fallen criterion as the README / web player
OBS_DIM = 74
OBS_LAYOUT = dict(q=(0, 20), prev_action=(20, 40), gravity=(40, 43), command=(43, 46), phase=(46, 48), target=(48, 68), acc=(68, 71), acc_prev=(71, 74))
OBS_DIM_NOACC = 68     # layouts without the accelerometer block (older policies; the runtime and the web players still run them)
G = 9.81               # m/s^2; the accelerometer block is in units of g
ACC_MIN, ACC_MAX = 5.0, 15.0   # |a| outside this (impact / free fall) is an invalid reading, as in open-alpha2 Alpha2PolicyIo.gravityBase
HEAD_YAW, HEAD_PITCH = 18, 19  # joint indices of head_yaw / head_pitch

# Tunable push / reward weights. Override with env var ALPHA2_CFG (JSON), e.g. ALPHA2_CFG='{"push_force": 5, "w_smooth": 0.05}'
# (the web player's cloud-training panel / train.yml `cfg` input sets it). Values are clamped to the ranges below; unknown keys are ignored.
# push_steps = how long one push is held in units of 0.02 s (1 = 20 ms, 5 = 0.1 s = half a control step; default 6 N x 0.1 s).
# w_res = residual tasks (walk_lib, walk_ref): penalty w_res * sum(action^2).  Without it the policy pegged the residual at +-1 (it then scored ~half of the zero-residual reference).
# w_vel = walk_lib: weight of the velocity-tracking reward (max 1 x w_vel per step; 2.0 after the first training: the policy gave up speed for stability).
# w_cap = walk_lib: penalty w_cap * overspeed^2 when the slowly averaged speed along the commanded axis is more than LIB_CAP (1.4) x the speed of the official action (rl/ref/lib.json 'measured', per entry);
# overspeed = (v - cap) / cap.  The velocity reward now also aims at the speed of the official action of the selected entry (`v_ref`), not at the symmetric nominal speed of the axis: the nominal speed
# is only the command magnitude (obs / keyboard); turn right is 0.16 rad/s officially but nominal is 0.29, and the first trained policies turned right at 0.38 rad/s, 2.4x the official action.
# w_alt = bonus per control step in which the single-support foot is the OTHER one than at the last single-support step (walking commands: gives a gradient towards
# alternating steps long before the body moves; w_air is paid for single support without the old 'x speed' factor, which paid nothing until the robot already walked).
# w_step = push recovery by STEPPING (stand, and walk with a zero command): for RECOVER_STEPS control steps after a push the pose / speed penalties are
# relaxed and single-support (one foot in the air = a step) is rewarded; outside that window stepping on the spot is penalised.
# cmd_vx / cmd_vy / cmd_wz = maximum velocity command of the walk task (m/s, m/s, rad/s). obs layout, CTRL_DT, SCALE_* are NOT tunable
# (they must match web/mj-sim.js).
_DEF = dict(push_force=6.0, push_steps=5.0, push_prob=0.7, w_tilt=2.0, w_pose=0.1, w_smooth=0.02, w_torque=0.002, w_track=1.0, w_up=0.5, w_stand=1.0,
            w_air=0.5, w_step=0.5, w_alt=0.3, w_res=0.02, w_vel=2.0, w_cap=1.0, cmd_vx=0.03, cmd_vy=0.02, cmd_wz=0.3)
_LIM = dict(push_force=(0, 80), push_steps=(1, 25), push_prob=(0, 1), w_tilt=(0, 10), w_pose=(0, 2), w_smooth=(0, 1), w_torque=(0, 0.05), w_track=(0, 5), w_up=(0, 5), w_stand=(0, 10),
            w_air=(0, 3), w_step=(0, 3), w_alt=(0, 3), w_res=(0, 1), w_vel=(0, 5), w_cap=(0, 5), cmd_vx=(0, 0.3), cmd_vy=(0, 0.2), cmd_wz=(0, 2))
def _load_cfg():
    c = dict(_DEF)
    try: u = json.loads(os.environ.get('ALPHA2_CFG') or '{}')
    except ValueError: u = {}
    if isinstance(u, dict):
        for k, (lo, hi) in _LIM.items():
            v = u.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v): c[k] = float(min(hi, max(lo, v)))
    return c
CFG = _load_cfg()

def _q_default():
    """joint names (servo order) -> default angle.  The default pose is the ZERO pose (q = 0: standing, arms down, legs straight = the PC software's
    model pose), NOT the q_init stance of config/servo_map.yaml (arms out, hips / knees flexed): stand / walk are trained, tested and pushed around it."""
    q = {}
    for l in open(os.path.join(PKG, 'config', 'servo_map.yaml')):
        m = re.search(r'joint: (\w+)', l)
        if m: q[m.group(1)] = 0.0
    return q

LOCKED_JOINTS = ('head_yaw_joint', 'head_pitch_joint', 'r_hand_joint', 'l_hand_joint')   # stand / walk: no effect on balance, so the policy may not move them (the unmasked policies saturated them at +-28.6 deg)
MASK_LOCKED = np.array([0.0 if n in LOCKED_JOINTS else 1.0 for n in _q_default()])   # applied to the action in _apply() AND baked into the exported ONNX ('action' and 'delta')

def load_ref(path):
    R = json.load(open(path)); return np.array(R['q']), R.get('dt', 0.02), R.get('loop')

def ref_at(q, dt, loop, t):
    """reference joint target at control step t (time t*CTRL_DT), linearly interpolated from the 50 Hz reference; the loop window [a,b) (50 Hz steps) repeats"""
    x = t * CTRL_DT / dt
    if loop and x >= loop[1]: a, b = loop; x = a + (x - a) % (b - a)
    x = min(max(x, 0.0), len(q) - 1.0); i = int(x); j = min(i + 1, len(q) - 1); f = x - i
    return q[i] * (1 - f) + q[j] * f


class Alpha2Env(gym.Env):
    """Task 'stand': keep balance under random pushes, with domain randomisation. Base class of all tasks."""
    SCALE = SCALE_STAND; EP = EP_STAND; GAIT_PERIOD = GAIT_PERIOD; MASK = MASK_LOCKED
    Z0 = 0.2241                       # base height standing in the zero pose (feet 2 mm above base_footprint 0.2206, + 1.5 mm drop)
    def __init__(self, randomize=True, push=True, seed=None):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(PKG, 'mujoco', 'alpha2.xml')); self.d = mujoco.MjData(self.m)
        assert abs(self.m.opt.timestep - PHYS_DT) < 1e-9, 'mujoco/alpha2.xml timestep must be %g' % PHYS_DT
        qd = _q_default(); J, A, B, G = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
        names = list(qd)
        self.qadr = np.array([self.m.jnt_qposadr[mujoco.mj_name2id(self.m, J, n)] for n in names])
        self.act = np.array([mujoco.mj_name2id(self.m, A, 'act_' + n) for n in names])
        self.q0 = np.array([qd[n] for n in names]); self.lo = self.m.actuator_ctrlrange[self.act, 0]; self.hi = self.m.actuator_ctrlrange[self.act, 1]
        assert len(names) == 20
        self.gid = mujoco.mj_name2id(self.m, G, 'ground'); self.fb = [mujoco.mj_name2id(self.m, B, n) for n in ('r_ankle_roll_link', 'l_ankle_roll_link')]
        self.lo_deg = np.floor(np.degrees(self.lo) + 0.5); self.hi_deg = np.floor(np.degrees(self.hi) + 0.5)   # joint range in whole servo degrees (the limits are whole degrees)
        self.nom = dict(ipos=self.m.body_ipos.copy(), fric=self.m.geom_friction.copy(), mass=self.m.body_mass.copy(), inert=self.m.body_inertia.copy(),
                        gain=self.m.actuator_gainprm.copy(), bias=self.m.actuator_biasprm.copy(), frc=self.m.actuator_forcerange.copy())
        self.randomize, self.push = randomize, push
        self.pleft, self.pvec = 0.0, np.zeros(2)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32); self.action_space = spaces.Box(-1, 1, (20,), np.float32)
        self.rng = np.random.default_rng(seed); self.prev = np.zeros(20); self.cmd = np.zeros(3); self.cmd_fixed = None; self.t = 0; self.lat = 0; self.since_push = 10 ** 6; self.single = 0.0
        self.cur = np.zeros(20); self.sp = np.zeros(20); self.zero_off = np.zeros(20)     # commanded pose (whole servo deg), servo set-point (rad), servo zero error (rad)
        self.pp = None; self.contact = (True, True); self.last_side = None; self.acc = np.array([0, 0, -1.0]); self.acc_prev = self.acc.copy(); self.g_obs = self.acc.copy(); self.mount = np.eye(3); self.acc_bias = np.zeros(3); self.acc_sigma = 0.0

    # ---- hooks of the tasks ----
    def target(self, t): return self.q0                 # base target the action is a residual around
    def phase(self):   # free-running clock (stand / walk); the player only needs to know whether a reference is loaded
        ph = 2 * np.pi * (self.t * CTRL_DT) / self.GAIT_PERIOD; return float(np.sin(ph)), float(np.cos(ph))
    def command(self): return np.zeros(3)

    def _dr(self):
        m, n, r, R = self.m, self.nom, self.rng, self.randomize
        m.geom_friction[:] = n['fric']; m.geom_friction[:, 0] = r.uniform(0.4, 1.2) if R else 0.8   # contact uses the max of both geoms -> set all
        s = r.uniform(0.9, 1.1) if R else 1.0; pb = r.uniform(0.95, 1.05, m.nbody) if R else np.ones(m.nbody)   # global mass scale x per-body error
        m.body_mass[:] = n['mass'] * s * pb; m.body_inertia[:] = n['inert'] * (s * pb)[:, None]
        m.body_ipos[:] = n['ipos']
        if R: m.body_ipos[1] += r.uniform(-1, 1, 3) * np.array([0.01, 0.01, 0.005])               # the inertials are placeholders: move the base centre of mass (+-1 cm)
        kp = r.uniform(0.7, 1.3) * r.uniform(0.85, 1.15, 20) if R else np.ones(20)               # global x per-servo stiffness
        m.actuator_gainprm[:] = n['gain']; m.actuator_biasprm[:] = n['bias']
        m.actuator_gainprm[self.act, 0] *= kp; m.actuator_biasprm[self.act, 1] *= kp
        m.actuator_forcerange[:] = n['frc'] * (r.uniform(0.6, 1.0) if R else 1.0)   # no torque-speed curve is modelled: real torque is below stall
        self.zero_off = np.clip(r.normal(0, 1.5, 20), -3, 3) * (np.pi / 180) if R else np.zeros(20)   # servo zero not exactly at q = 0 (joint direction / zero are not measured on the robot)
        # accelerometer: mounting rotation (the axes are only assumed to be aligned with the head frame), bias and per-sample noise (m/s^2)
        ax = r.normal(size=3); ax = ax / np.linalg.norm(ax); ang = np.clip(r.normal(0, 1.5), -3, 3) * np.pi / 180 if R else 0.0
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); self.mount = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
        self.acc_bias = r.normal(0, 0.1, 3) if R else np.zeros(3); self.acc_sigma = 0.1 if R else 0.0

    def _ctrl_of(self, sp): return np.clip(sp + self.zero_off, self.lo, self.hi)           # actuator ctrl for a servo set-point (the physical servo carries its zero error)

    def _set_pose(self, q):
        """the robot starts with every servo at pose q: commanded (whole degrees), set-point and actuator ctrl"""
        self.cur = np.clip(np.floor(np.degrees(np.asarray(q, float)) + 0.5), self.lo_deg, self.hi_deg); self.sp = np.radians(self.cur)
        self.d.ctrl[self.act] = self._ctrl_of(self.sp)

    @staticmethod
    def head_to_base(v, qyaw, qpitch):
        """vector in the head frame -> base frame: Rz(-qyaw) * Ry(qpitch) (open-alpha2 Alpha2PolicyIo.gravityBase)"""
        cp, sp = np.cos(qpitch), np.sin(qpitch); x1 = cp * v[0] + sp * v[2]; y1 = v[1]; z1 = -sp * v[0] + cp * v[2]; cy, sy = np.cos(-qyaw), np.sin(-qyaw)
        return np.array([cy * x1 - sy * y1, sy * x1 + cy * y1, z1])

    def _sense(self, reset=False, sensor=False):
        """the accelerometer sample of this control step: acc = raw specific force in g (base frame, rest = (0,0,-1)), g_obs = its direction; acc_prev = last step's acc.
        reset=True: start of an episode, the robot is at rest, so acc = acc_prev = the exact gravity direction (the model has not settled yet, the sensor would read the
        placement transient); sensor=True: use the sensor anyway (get-up: after the 1 s lying settle the reading is valid)"""
        d = self.d; f = d.sensordata[:3].copy()
        if reset and not sensor: f = np.zeros(3)
        if self.randomize: f = self.mount @ f + self.acc_bias + self.rng.normal(0, self.acc_sigma, 3)
        mag = float(np.linalg.norm(f)); ok = ACC_MIN <= mag <= ACC_MAX
        if ok:
            acc = self.head_to_base(-f / G, np.radians(self.cur[HEAD_YAW]), np.radians(self.cur[HEAD_PITCH]))
        elif reset:
            acc = d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0])
        else: acc = self.acc                                           # invalid reading (impact / free fall): keep the last one
        self.acc_prev = acc.copy() if reset else self.acc.copy(); self.acc = acc; self.g_obs = acc / np.linalg.norm(acc)

    def _latency(self):   # physics steps by which a new command arrives late (serial + scheduling): per-episode base + per-step jitter
        return int(np.clip(self.lat + self.rng.integers(-5, 6), 0, 30)) if self.randomize else self.lat

    def set_cfg(self, **kw):   # change reward / push parameters (train.py: push warm-up + ramp); values are clamped like the environment variables.
        # push_prob is per ENVIRONMENT (None = back to CFG): the evaluation environment of train.py lives in the same process as a DummyVecEnv and must keep the final push_prob
        out = {}
        for k, v in kw.items():
            if k == 'push_prob': self.pp = None if v is None else float(min(max(v, 0.0), 1.0)); out[k] = CFG[k] if self.pp is None else self.pp
            elif k in _LIM: lo, hi = _LIM[k]; CFG[k] = float(min(max(v, lo), hi)); out[k] = CFG[k]
        return out
    def _obs(self):
        return np.concatenate([np.radians(self.cur) - self.q0, self.prev, self.g_obs, self.command(), self.phase(), self.target(self.t) - self.q0, self.acc, self.acc_prev]).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        self._dr(); d = self.d; mujoco.mj_resetData(self.m, d)
        d.qpos[:7] = [0, 0, self.Z0, 1, 0, 0, 0]; d.qpos[self.qadr] = self.q0
        if self.randomize: d.qpos[self.qadr] += self.rng.normal(0, 0.03, 20)
        self._set_pose(self.q0)
        mujoco.mj_forward(self.m, d); self.t = 0; self.pleft = 0.0; self.prev[:] = 0; self.since_push = 10 ** 6; self.single = 0.0; self.last_side = None; self.contact = (True, True)
        self._sense(reset=True)
        self.lat = 5 * int(self.rng.integers(0, 5)) if self.randomize else 0      # base command latency 0 / 10 / 20 / 30 / 40 ms (+ jitter per step, see _latency)
        return self._obs(), {}

    def _maybe_push(self):   # random horizontal push on the body: every 2 s with probability push_prob, push_force N held push_steps * 0.02 s
        if self.push and self.t % PUSH_EVERY == PUSH_EVERY // 2 and self.rng.random() < (CFG['push_prob'] if self.pp is None else self.pp):
            self.pvec = self.rng.uniform(-1, 1, 2) * CFG['push_force']; self.pleft = CFG['push_steps'] * 0.02; self.since_push = 0

    def _sim(self, cmd):
        """DECIM physics steps.  cmd = the commanded pose (whole servo degrees).  The servo set-point moves linearly from where it is to cmd over MOVE_STEPS physics steps
        (starting `lat` steps late), then holds; the position actuator tracks it.  Also the push and foot-contact bookkeeping.
        returns the fraction of the control step spent in single support"""
        d = self.d; self._maybe_push(); nph = min(DECIM, int(np.ceil(self.pleft / PHYS_DT - 1e-9))) if self.pleft > 0 else 0
        if nph: d.xfrc_applied[1, :2] = self.pvec
        single = 0; n = 0; sp0 = self.sp.copy(); target = np.radians(cmd); lat = self._latency()
        # the whole servo ramp of this control step at once (same arithmetic as the JS players, element by element): fr = 0 while the command is late, then linear over MOVE_STEPS
        ks = np.arange(DECIM); fr = np.where(ks < lat, 0.0, np.minimum(1.0, (ks - lat + 1) / MOVE_STEPS))
        S = sp0[None, :] + (target - sp0)[None, :] * fr[:, None]; C = np.clip(S + self.zero_off, self.lo, self.hi)[:, :]
        step, act, m = mujoco.mj_step, self.act, self.m
        for k in range(DECIM):
            if nph and k == nph: d.xfrc_applied[1, :2] = 0
            d.ctrl[act] = C[k]
            step(m, d)
            if k % 5 == 4: n += 1; single += len(self._feet_set()) == 1
        s = S[-1]
        self.contact = tuple(b in self._feet_set() for b in self.fb)   # (right, left) foot on the ground at the end of the step
        self.pleft = max(0.0, self.pleft - nph * PHYS_DT); self.sp = s; self.cur = np.asarray(cmd, float)
        d.xfrc_applied[:] = 0; self.since_push += 1; self.single = single / max(n, 1); self._sense()
        return self.single

    def _feet_set(self):   # the foot bodies touching the ground (vectorised over the contact list)
        d = self.d; n = d.ncon
        if n == 0: return set()
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]; other = np.where(g1 == self.gid, g2, np.where(g2 == self.gid, g1, -1)); other = other[other >= 0]
        return set(self.m.geom_bodyid[other].tolist()) & set(self.fb)

    def _feet(self): return len(self._feet_set())   # number of feet touching the ground

    def cmd_of(self, target_q):
        """commanded pose for a target q: whole servo degrees, clamped to the joint range, at most STEP_DEG_MAX away from the previous command (PolicyRunner.loop)"""
        want = np.clip(np.floor(np.degrees(target_q) + 0.5), self.lo_deg, self.hi_deg)
        return self.cur + np.clip(want - self.cur, -STEP_DEG_MAX, STEP_DEG_MAX)

    def _apply(self, a):
        a = np.clip(a, -1, 1).astype(np.float64) * self.MASK
        return a, self.cmd_of(self.target(self.t) + self.SCALE * a)

    def _recovering(self): return self.since_push <= RECOVER_STEPS   # (since_push was already advanced by _sim: 1 = the step of the push)

    def _tilt(self):
        zz = self.d.xmat[1].reshape(3, 3)[2, 2]; return float(np.arccos(np.clip(zz, -1, 1)))

    def step(self, a):
        a, ctrl = self._apply(a); single = self._sim(ctrl); d = self.d; self.t += 1
        tilt = self._tilt(); z = d.qpos[2]; fallen = z < FALL_Z or tilt > FALL_TILT
        dq = d.qpos[self.qadr] - self.q0; rec = self._recovering(); k = 0.2 if rec else 1.0     # recovering from a push: pose / speed penalties relaxed
        r = (1.0 - CFG['w_tilt'] * tilt ** 2 - k * CFG['w_pose'] * np.sum(dq ** 2) - CFG['w_smooth'] * np.sum((a - self.prev) ** 2) - CFG['w_torque'] * np.sum(d.actuator_force[self.act] ** 2)
             - k * 0.5 * np.sum(d.qvel[:2] ** 2) + (CFG['w_step'] * single if rec else -0.4 * CFG['w_step'] * single))
        self.prev = a.copy()
        return self._obs(), float(-5.0 if fallen else r), bool(fallen), self.t >= self.EP, {}


def _sample_command(rng, vmax):
    """velocity command like mjlab_microban: 15 % stand still, 15 % turn on the spot, otherwise a random (vx, vy, wz)"""
    u = rng.random(); vx, vy, wz = vmax
    if u < 0.15: return np.zeros(3)
    if u < 0.30: return np.array([0, 0, rng.choice([-1, 1]) * rng.uniform(0.5, 1.0) * wz])
    c = np.array([rng.uniform(-vx, vx), rng.uniform(-vy, vy), rng.uniform(-wz, wz)])
    return c if np.any(np.abs(c) > [0.15 * vx, 0.15 * vy, 0.15 * wz]) else np.zeros(3)


class WalkEnv(Alpha2Env):
    """Velocity walking: track a commanded (vx, vy, wz) in the heading frame - forward, backward, sideways and turning, changing every 4 s
    (like Rhoban/mjlab_microban's velocity task, but with the Alpha 2's sensors: gravity only, no angular velocity).  No reference motion.
    Reward = velocity tracking (exp kernels, gated by motion in the commanded direction) + single-support (gait) bonus while walking + alive
    - tilt / pose / smoothness / torque penalties.
    A free-running gait clock (period GAIT_PERIOD) is given as phase features.
    Set env.cmd_fixed = (vx, vy, wz) to hold one command (evaluation / play)."""
    SCALE = SCALE_WALK; EP = EP_WALK; GAIT_PERIOD = 3.8   # the official forward walk loop (rl/ref/forward.json: frames 300..490 at 50 Hz = 3.8 s)
    SIG_LIN, SIG_ANG = 0.03, 0.3       # wide enough that the official ~1.4 cm/s walk earns useful tracking reward at a 3 cm/s command; standing still earns almost none
    def command(self): return self.cmd
    def _new_cmd(self):
        self.cmd = np.array(self.cmd_fixed, float) if self.cmd_fixed is not None else _sample_command(self.rng, (CFG['cmd_vx'], CFG['cmd_vy'], CFG['cmd_wz']))
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self._new_cmd(); return self._obs(), {}
    def step(self, a):
        a, ctrl = self._apply(a); single = self._sim(ctrl); d = self.d; self.t += 1
        R = d.xmat[1].reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(yaw), np.sin(yaw)
        vb = np.array([c * d.qvel[0] + s * d.qvel[1], -s * d.qvel[0] + c * d.qvel[1]]); wz = float((R @ d.qvel[3:6])[2])
        tilt = self._tilt(); z = d.qpos[2]; fallen = z < FALL_Z or tilt > FALL_TILT
        walking = bool(np.any(np.abs(self.cmd) > 1e-6)); dq = d.qpos[self.qadr] - self.q0; rec = self._recovering() and not walking   # zero command + just pushed: step to catch yourself
        r_lin = np.exp(-np.sum((self.cmd[:2] - vb) ** 2) / self.SIG_LIN ** 2); r_ang = np.exp(-(self.cmd[2] - wz) ** 2 / self.SIG_ANG ** 2)
        speed, cnorm = float(np.linalg.norm(vb)), float(np.linalg.norm(self.cmd[:2]))
        # Only pay the tracking reward for real motion in the commanded direction.  The Gaussian alone still gave a standing robot
        # ~half of the linear reward at a 2-3 cm/s command, which is the local optimum every walk policy fell into: it stood still.
        if walking:
            # Ignore command axes below the same 15 % band that _sample_command() treats as zero, so a tiny/noisy component cannot
            # hand out tracking reward for standing still through 1 / cmd.  Gate = progress along each active axis (0..1).
            lin = self.cmd[:2] if cnorm > 0.15 * math.hypot(CFG['cmd_vx'], CFG['cmd_vy']) else np.zeros(2)
            ang = self.cmd[2] if abs(self.cmd[2]) > 0.15 * CFG['cmd_wz'] else 0.0
            parts = []
            if lin.any(): parts.append(float(np.clip(np.dot(vb, lin) / (cnorm * cnorm), 0.0, 1.0)))
            if ang: parts.append(float(np.clip(wz / ang, 0.0, 1.0)))
            gate = float(np.mean(parts)) if parts else 1.0
            r_lin *= gate; r_ang *= gate
            stand_pen = -0.2 * (1.0 - gate)
        else:
            stand_pen = 0.0
        c = self.contact; side = (0 if c[0] else 1) if c[0] != c[1] else None; alt = 0.0   # which single-support foot (0 right, 1 left): a change of side = one alternating step
        if side is not None:
            if self.last_side is not None and side != self.last_side: alt = 1.0
            self.last_side = side
        air = CFG['w_air'] * single + CFG['w_alt'] * alt if walking else CFG['w_step'] * single if rec else -0.4 * CFG['w_step'] * single
        r = (0.05 + CFG['w_track'] * (r_lin + r_ang) + air + stand_pen
             - CFG['w_tilt'] * tilt ** 2 - CFG['w_pose'] * (0.3 if walking else 0.2 if rec else 1.0) * np.sum(dq ** 2)
             - CFG['w_smooth'] * np.sum((a - self.prev) ** 2) - CFG['w_torque'] * np.sum(d.actuator_force[self.act] ** 2) - 0.05 * np.sum(d.qvel[3:5] ** 2))
        self.prev = a.copy(); self.vb, self.wz = vb, wz
        if self.t % CMD_EVERY == 0: self._new_cmd()
        return self._obs(), float(-5.0 if fallen else r), bool(fallen), self.t >= self.EP, {}


class WalkRefEnv(Alpha2Env):
    """Imitation walking (the previous 'walk'): track the official forward .ubx walk (rl/ref/*.json from rl/make_ref.mjs); the policy outputs a residual
    around the reference joint targets so it can balance. The reference = start-up, then the exact gait loop repeated.  Forward only."""
    SCALE = SCALE_REF; EP = EP_WALK; Z0 = 0.2221; MASK = np.ones(20)   # the reference starts from the q_init stance
    def __init__(self, ref=os.path.join(PKG, 'rl', 'ref', 'forward.json'), **kw):
        super().__init__(**kw); self.ref, self.rdt, self.loop = load_ref(ref); assert self.loop
    def target(self, t): return ref_at(self.ref, self.rdt, self.loop, t)
    def phase(self):
        a, b = self.loop; x = self.t * CTRL_DT / self.rdt
        if x < a: return 0.0, 0.0
        ph = 2 * np.pi * (x - a) / (b - a); return float(np.sin(ph)), float(np.cos(ph))
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); d = self.d; q0 = self.target(0); d.qpos[self.qadr] = q0; self._set_pose(q0)
        if self.randomize: d.qpos[self.qadr] += self.rng.normal(0, 0.02, 20)
        mujoco.mj_forward(self.m, d); self.t = 0; self._sense(reset=True); return self._obs(), {}
    def step(self, a):
        a, ctrl = self._apply(a); qr = self.target(self.t); self._sim(ctrl); d = self.d; self.t += 1
        tilt = self._tilt(); z = d.qpos[2]; fallen = z < FALL_Z or tilt > FALL_TILT
        err = np.mean((d.qpos[self.qadr] - qr) ** 2)
        r = 0.5 + CFG['w_track'] * np.exp(-60 * err) - CFG['w_tilt'] * tilt ** 2 - CFG['w_smooth'] * np.sum((a - self.prev) ** 2) - CFG['w_torque'] * np.sum(d.actuator_force[self.act] ** 2) - 0.5 * d.qvel[1] ** 2 - CFG['w_res'] * np.sum(a ** 2)
        self.prev = a.copy()
        return self._obs(), float(-5.0 if fallen else r), bool(fallen), self.t >= self.EP, {}


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# walk_lib: command-selected reference library.  Entries = the official .ubx actions (rl/make_lib.py -> rl/ref/lib.json): stand (zero pose), forward, back,
# sidestep left / right, turn left / right.  The velocity command selects the entry (dominant axis, see lib_select), the policy outputs a small residual
# around that reference to keep the balance.  Switching to another entry blends the target from the pose commanded at the switch into the new
# reference over LIB_BLEND control steps; the new reference starts at its own frame 0 (the q_init stance).  The web players (web/mj-sim.js, web/policy-sim.js)
# implement exactly the same selection / blend / phase (tested by rl/dump_parity.py + web/tools/test-policy.mjs).
LIB_NAMES = ('stand', 'fwd', 'back', 'left', 'right', 'turnl', 'turnr')
LIB_BLEND = 5            # control steps (1 s at 200 ms)
LIB_CAP = 1.4            # speed limit of the w_cap penalty = LIB_CAP x the speed of the official action (measured on a slow average, VEL_SLOW: the gait ripples a lot)
LIB_DEADBAND = 0.5       # an entry is selected when its axis has at least this fraction of the nominal speed, else 'stand'
LIB_PROB = (0.2, 0.2, 0.1, 0.12, 0.12, 0.13, 0.13)   # training command mix, in LIB_NAMES order
LIB_SEQ = ('fwd', 'left', 'stand', 'turnl', 'back', 'right', 'turnr')   # rl/evaluate.py command sequence: every entry once, 8 s each, every segment is an entry switch
LIB_CMD_EVERY = int(round(8 / CTRL_DT))               # the official forward / back walk needs ~4.7 s of start-up before its gait loop, so commands are held 8 s


def lib_cmd(i, nominal):
    """the nominal velocity command (vx, vy, wz) of entry i (0 = stand)"""
    u = np.zeros(3)
    if i: u[(i - 1) // 2] = (1.0 if (i - 1) % 2 == 0 else -1.0) * nominal[(i - 1) // 2]
    return u


def lib_select(cmd, nominal):
    """entry index of a velocity command (vx, vy, wz): the axis with the largest cmd / nominal decides; 1 + 2 * axis + (0 if positive else 1)"""
    z = np.asarray(cmd, float) / np.asarray(nominal, float); i = int(np.argmax(np.abs(z)))
    return 0 if abs(z[i]) < LIB_DEADBAND else 1 + 2 * i + (0 if z[i] > 0 else 1)


def load_lib(path):
    R = json.load(open(path)); meas = R.get('measured', {})   # open-loop speed of every official action in the simulation (rl/make_lib.py)
    ents = [None] + [dict(name=e['name'], q=np.array(e['q']), dt=e.get('dt', 0.02), loop=e['loop'], v_ref=abs(float((meas.get(e['name']) or {}).get('v', [0, 0, 0])[(i - 1) // 2])) or float(R['nominal'][(i - 1) // 2])) for i, e in enumerate(R['lib'][1:], 1)]   # v_ref: speed of the official action along its axis (fallback: nominal)
    assert [e['name'] if e else 'stand' for e in ents] == list(LIB_NAMES), 'lib.json entries must be ' + ', '.join(LIB_NAMES)
    return ents, np.array(R['nominal'], float)


class WalkLibEnv(Alpha2Env):
    """Velocity walking with a command-selected reference library + residual policy (see the block comment above).  env.cmd_fixed = one of the nominal commands to hold it."""
    SCALE = SCALE_REF; EP = EP_WALK; MASK = MASK_LOCKED; SMOOTH = 0.5; SIG = 0.75; VEL_EMA = 0.1; VEL_SLOW = 0.05   # velocity reward width = SIG x the nominal speed of the axis (the body velocity of ONE control step is noisy, so not tighter)
    def __init__(self, ref=os.path.join(PKG, 'rl', 'ref', 'lib.json'), **kw):
        super().__init__(**kw); self.lib, self.nominal = load_lib(ref); self.entry = 0; self.k0 = 0; self.bfrom = self.q0.copy(); self.sel_pre = None; self.cmd_seq = None; self.vema = np.zeros(3); self.vslow = np.zeros(3)
    def command(self): return self.cmd
    def _new_cmd(self):
        if self.cmd_fixed is not None: self.cmd = np.array(self.cmd_fixed, float); return
        if self.cmd_seq is not None: self.cmd = np.array(self.cmd_seq[(self.t // LIB_CMD_EVERY) % len(self.cmd_seq)], float); return   # evaluation: a fixed sequence, one entry per LIB_CMD_EVERY
        self.cmd = lib_cmd(int(self.rng.choice(len(LIB_NAMES), p=LIB_PROB)), self.nominal)
    def _select(self):   # a different entry: restart it at its frame 0 and blend from the pose commanded now
        e = lib_select(self.cmd, self.nominal)
        if e != self.entry: self.sel_pre = (self.entry, self.k0, self.bfrom.copy()); self.entry, self.k0, self.bfrom = e, self.t, np.radians(self.cur)
    def target(self, t):
        if self.entry == 0: base = self.q0
        else: E = self.lib[self.entry]; base = ref_at(E['q'], E['dt'], E['loop'], t - self.k0)
        w = min(1.0, (t - self.k0) / LIB_BLEND); return self.bfrom * (1 - w) + base * w
    def phase(self):
        if self.entry == 0: return 0.0, 0.0
        E = self.lib[self.entry]; a, b = E['loop']; x = (self.t - self.k0) * CTRL_DT / E['dt']
        if x < a: return 0.0, 0.0
        ph = 2 * np.pi * (x - a) / (b - a); return float(np.sin(ph)), float(np.cos(ph))
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self.entry = 0; self.k0 = 0; self.bfrom = self.q0.copy(); self.sel_pre = None; self.vema = np.zeros(3); self.vslow = np.zeros(3); self._new_cmd(); self._select(); return self._obs(), {}
    def step(self, a):
        a, ctrl = self._apply(a); qr = self.target(self.t); d = self.d; R0 = d.xmat[1].reshape(3, 3); yaw0 = np.arctan2(R0[1, 0], R0[0, 0]); p0 = d.qpos[:2].copy()
        single = self._sim(ctrl); self.t += 1; self.sel_pre = None   # sel_pre = (entry, k0, bfrom) before a switch made at the end of this step (rl/dump_parity.py)
        R = d.xmat[1].reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(yaw), np.sin(yaw)
        vb = np.array([c * d.qvel[0] + s * d.qvel[1], -s * d.qvel[0] + c * d.qvel[1]]); wz = float((R @ d.qvel[3:6])[2])
        tilt = self._tilt(); z = d.qpos[2]; fallen = z < FALL_Z or tilt > FALL_TILT
        common = CFG['w_tilt'] * tilt ** 2 + self.SMOOTH * CFG['w_smooth'] * np.sum((a - self.prev) ** 2) + CFG['w_torque'] * np.sum(d.actuator_force[self.act] ** 2) + CFG['w_res'] * np.sum(a ** 2)
        # the velocity of ONE control step is mostly gait oscillation (std 1.3 - 6 x its mean), so the reward uses an exponential moving average of the displacement / dt (time constant 1 / VEL_EMA steps = 2 s: noise 11 - 74 % of the mean)
        c0, s0 = np.cos(yaw0), np.sin(yaw0); dp = d.qpos[:2] - p0; dyaw = (yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi
        vec = np.array([(c0 * dp[0] + s0 * dp[1]) / CTRL_DT, (-s0 * dp[0] + c0 * dp[1]) / CTRL_DT, dyaw / CTRL_DT])
        self.vema = (1 - self.VEL_EMA) * self.vema + self.VEL_EMA * vec; self.vslow = (1 - self.VEL_SLOW) * self.vslow + self.VEL_SLOW * vec
        if self.entry != 0:   # walking: follow the reference + move as commanded + alternate the support foot
            err = np.mean((d.qpos[self.qadr] - qr) ** 2); cs = self.contact; side = (0 if cs[0] else 1) if cs[0] != cs[1] else None; alt = 0.0
            if side is not None:
                if self.last_side is not None and side != self.last_side: alt = 1.0
                self.last_side = side
            ax = (self.entry - 1) // 2; sgn = 1.0 if (self.entry - 1) % 2 == 0 else -1.0; vr = self.lib[self.entry]['v_ref']   # aim at the speed of THIS official action
            tgt = np.zeros(3); tgt[ax] = sgn * vr; sg = self.SIG * self.nominal; sg[ax] = self.SIG * vr
            r_vel = 0.5 * (np.exp(-np.sum(((tgt[:2] - self.vema[:2]) / sg[:2]) ** 2)) + np.exp(-((tgt[2] - self.vema[2]) / sg[2]) ** 2))
            cap = LIB_CAP * vr; over = max(0.0, (sgn * self.vslow[ax] - cap) / cap)   # speed limit
            r = 0.5 + CFG['w_track'] * np.exp(-60 * err) + CFG['w_vel'] * r_vel + CFG['w_alt'] * alt - CFG['w_cap'] * over ** 2 - common - 0.05 * np.sum(d.qvel[3:5] ** 2)
        else:                 # stand: the 'stand' task reward (balance, push recovery by stepping)
            dq = d.qpos[self.qadr] - self.q0; rec = self._recovering(); k = 0.2 if rec else 1.0
            r = 1.0 - common - k * CFG['w_pose'] * np.sum(dq ** 2) - k * 0.5 * np.sum(d.qvel[:2] ** 2) + (CFG['w_step'] * single if rec else -0.4 * CFG['w_step'] * single)
        self.prev = a.copy(); self.vb, self.wz = vb, wz
        if self.t % LIB_CMD_EVERY == 0: self._new_cmd(); self._select()
        return self._obs(), float(-5.0 if fallen else r), bool(fallen), self.t >= self.EP, {}


GETUP_QUAT = {'back': [np.sqrt(.5), 0, -np.sqrt(.5), 0], 'front': [np.sqrt(.5), 0, np.sqrt(.5), 0]}   # lying on the back (face up) / on the front (face down); body x = front, z = up
REF_DEFAULT = {'walk_ref': 'forward.json', 'walk_lib': 'lib.json', 'getup_back': 'backstand.json', 'getup_front': 'frontstand.json'}


class GetUpEnv(Alpha2Env):
    """Get up from lying on the floor and stay standing.  mode 'back' = lying on the back, face up / head up (official action BackStand, 8 s)
    or 'front' = lying on the front, face down (official action FrontStand, 11.3 s).  Like WalkRefEnv the policy outputs a residual around the
    reference joint targets (rl/ref/backstand.json | frontstand.json from rl/make_ref.mjs); after the reference ends its last pose is held.
    phase features = (t / T (<= 1), 1 once the reference is over).  Episode = the reference + HOLD control steps (the robot has to be up and stay up).
    No termination on falling (it starts on the floor); reward = reference tracking + height/upright progress + a bonus while standing."""
    MASK = np.ones(20)
    SCALE, HOLD, SETTLE = SCALE_REF, int(round(3 / CTRL_DT)), int(round(1 / CTRL_DT))   # HOLD = 3 s standing after the reference, SETTLE = 1 s lying on the floor first
    def __init__(self, mode='back', ref=None, **kw):
        super().__init__(**kw); self.mode = mode
        self.ref, self.rdt, _ = load_ref(ref or os.path.join(PKG, 'rl', 'ref', REF_DEFAULT['getup_' + mode]))
        self.T = int(np.ceil((len(self.ref) - 1) * self.rdt / CTRL_DT)) + 1; self.EP = self.T + self.HOLD
    def target(self, t): return ref_at(self.ref, self.rdt, None, t)
    def phase(self): return min(self.t / self.T, 1.0), 1.0 if self.t >= self.T else 0.0
    def standing(self):
        d = self.d; return bool(d.xmat[1].reshape(3, 3)[2, 2] > np.cos(np.radians(20)) and d.qpos[2] > 0.19)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); m, d, rng = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)
        q = np.array(GETUP_QUAT[self.mode], float); n = 0.0; q0 = self.target(0)
        if self.randomize:   # random heading and a few degrees of tilt
            yaw = np.zeros(4); mujoco.mju_axisAngle2Quat(yaw, np.array([0.0, 0, 1]), rng.uniform(-0.35, 0.35)); tmp = np.zeros(4); mujoco.mju_mulQuat(tmp, yaw, q); q = tmp
            tilt = np.zeros(4); mujoco.mju_axisAngle2Quat(tilt, np.array([1.0, 0, 0]), rng.normal(0, 0.05)); tmp = np.zeros(4); mujoco.mju_mulQuat(tmp, q, tilt); q = tmp
            n = rng.uniform(0, 0.02)
        d.qpos[:7] = [0, 0, 0.10 + n, *q]; d.qpos[self.qadr] = q0 + (rng.normal(0, 0.02, 20) if self.randomize else 0); self._set_pose(q0)
        mujoco.mj_forward(m, d)
        for _ in range(self.SETTLE * DECIM):   # 1 s lying on the floor, holding the first reference pose
            d.ctrl[self.act] = self._ctrl_of(self.sp); mujoco.mj_step(m, d)
        self.t = 0; self.pleft = 0.0; self.prev[:] = 0; self._sense(reset=True, sensor=True)
        return self._obs(), {}
    def _maybe_push(self):   # pushes only make sense once the robot should be standing
        if self.t >= self.T: super()._maybe_push()
    def step(self, a):
        a, ctrl = self._apply(a); qr = self.target(self.t); self._sim(ctrl); d = self.d; self.t += 1
        zz = d.xmat[1].reshape(3, 3)[2, 2]; z = d.qpos[2]; err = np.mean((d.qpos[self.qadr] - qr) ** 2)
        prog = 0.5 * max(zz, 0.0) + 0.5 * min(z / 0.216, 1.0)
        r = CFG['w_track'] * np.exp(-30 * err) + CFG['w_up'] * prog + CFG['w_stand'] * float(self.standing()) - CFG['w_smooth'] * np.sum((a - self.prev) ** 2) - CFG['w_torque'] * np.sum(d.actuator_force[self.act] ** 2)
        self.prev = a.copy()
        return self._obs(), float(r), False, self.t >= self.EP, {}


TASKS = ('stand', 'walk', 'walk_ref', 'walk_lib', 'getup_back', 'getup_front')
def make_env(task, ref=None, **kw):
    """environment of a training task: stand | walk | walk_ref | walk_lib | getup_back | getup_front"""
    if task == 'stand': return Alpha2Env(**kw)
    if task == 'walk': return WalkEnv(**kw)
    if task == 'walk_lib': return WalkLibEnv(ref=ref or os.path.join(PKG, 'rl', 'ref', REF_DEFAULT['walk_lib']), **kw)
    if task == 'walk_ref': return WalkRefEnv(ref=ref or os.path.join(PKG, 'rl', 'ref', REF_DEFAULT['walk_ref']), **kw)
    if task in ('getup_back', 'getup_front'): return GetUpEnv(mode=task[6:], ref=ref, **kw)
    raise ValueError('unknown task ' + task)
