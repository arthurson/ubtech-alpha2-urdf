"""policy_nets.py + train.export_onnx: the exported ONNX gets the RAW observation and must equal the torch policy; fixed obs scale inside; tanh-bounded mean; locked joints = 0.
(needs torch + stable-baselines3 + onnxruntime; skipped otherwise)   python rl/test_policy_nets.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try: import torch, onnxruntime as ort; from stable_baselines3 import PPO; from stable_baselines3.common.vec_env import DummyVecEnv
except ImportError as e: print('SKIPPED (%s)' % e); sys.exit(0)
import numpy as np, alpha2_env as E
from policy_nets import Alpha2Policy, ScaledExtractor, POLICY_KWARGS, default_scale
import train

s = default_scale(74); L = E.OBS_LAYOUT
assert s.shape == (74,) and np.allclose(s[slice(*L['command'])], [1 / 0.03, 1 / 0.03, 1 / 0.3]) and np.all(s[slice(*L['gravity'])] == 1) and np.all(default_scale(68) == s[:68])
env = DummyVecEnv([lambda: E.make_env('walk', seed=0)]); m = PPO(Alpha2Policy, env, n_steps=64, batch_size=64, policy_kwargs=POLICY_KWARGS, seed=0)
assert isinstance(m.policy.features_extractor, ScaledExtractor) and isinstance(m.policy.action_net[-1], torch.nn.Tanh)
# the scale is applied inside the network: the command channel of a raw observation is multiplied
x = torch.zeros(1, 74); x[0, 43] = 0.03; assert abs(float(m.policy.features_extractor(x)[0, 43]) - 1.0) < 1e-6
# the mean is bounded even for an absurd observation (an unbounded mean saturated every joint of the old policies)
big = torch.full((1, 74), 50.0); mu = m.policy.get_distribution(big).distribution.mean; assert float(mu.abs().max()) <= 1.0
# ONNX == torch, raw obs in, locked joints exactly 0 in both outputs
d = tempfile.mkdtemp(); path = os.path.join(d, 'p.onnx'); train.export_onnx(m, path, 74, E.SCALE_WALK, E.MASK_LOCKED)
sess = ort.InferenceSession(path); e = E.make_env('walk', seed=1); o, _ = e.reset(seed=1); worst = 0
for _ in range(20):
    a, dl = sess.run(None, {'obs': o[None].astype(np.float32)}); p = np.clip(m.predict(o, deterministic=True)[0], -1, 1) * E.MASK_LOCKED
    worst = max(worst, float(np.abs(a[0] - p).max())); assert np.all(a[0][E.MASK_LOCKED == 0] == 0) and np.all(dl[0][E.MASK_LOCKED == 0] == 0) and np.allclose(dl, a * E.SCALE_WALK, atol=1e-6)
    o, *_ = e.step(a[0])
assert worst < 1e-5, worst
# a checkpoint round trip keeps the policy class (it must be importable by evaluate.py / autoloop.py, which is why it lives in policy_nets.py)
m.save(os.path.join(d, 'm')); m2 = PPO.load(os.path.join(d, 'm.zip')); assert isinstance(m2.policy, Alpha2Policy)
print('ALL POLICY_NETS TESTS PASSED')
