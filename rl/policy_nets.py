"""Policy network pieces shared by rl/train.py, rl/evaluate.py and rl/autoloop.py (they must live in an importable module: stable-baselines3 pickles
the policy class by reference, so a class defined in train.py (__main__) could not be loaded again by evaluate.py).

ScaledExtractor  fixed per-input scale in front of the MLP.  The velocity command is only ~0.02-0.05 in the 74-dim observation while every other block is
                 0.1-1, so without a scale the network barely sees it (measured: a trained walk policy gave the same action for +0.05 and -0.05 m/s).
                 The scale is a buffer of the policy, so the exported ONNX contains it (export_onnx() runs extract_features) and the web player /
                 robot runtime keep feeding the RAW observation - no JS change and no running statistics to carry around.
Alpha2Policy     ActorCriticPolicy whose action mean is squashed by tanh.  With an unbounded mean the env's clip(-1, 1) gives no gradient once the mean has drifted
                 outside +-1 (measured: most joints of a trained policy sat at exactly +-1 = +-28.6 deg), which freezes exploration and every penalty on the pose.
"""
import numpy as np, torch, torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy

# obs layout of rl/alpha2_env.py (OBS_LAYOUT).  command scale = 1 / (a typical command): vx 0.03 m/s, vy 0.03 m/s, wz 0.3 rad/s
_Q, _CMD, _TGT = 1.0 / 0.3, (1.0 / 0.03, 1.0 / 0.03, 1.0 / 0.3), 2.0
def default_scale(n=74):
    s = np.ones(74, np.float32); s[0:20] = _Q; s[43:46] = _CMD; s[48:68] = _TGT
    return s[:n]


class ScaledExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, scale=None):
        n = int(observation_space.shape[0]); super().__init__(observation_space, n)
        self.register_buffer('scale', torch.as_tensor(default_scale(n) if scale is None else np.asarray(scale, np.float32)))
    def forward(self, obs): return obs * self.scale


class Alpha2Policy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())   # same Parameter objects -> the optimizer built by super() still tracks them


POLICY_KWARGS = dict(features_extractor_class=ScaledExtractor, net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=nn.Tanh, log_std_init=-1.0)
