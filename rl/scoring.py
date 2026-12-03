"""Pure-python scoring of an evaluation result (see rl/evaluate.py); shared by evaluate.py and autoloop.py."""


def clip(v, lo, hi): return max(lo, min(hi, v))


def f50(forces, surv):
    """force at which survival falls below 50 % (linear interpolation); forces[0] if it is already below, forces[-1] if it never is"""
    if surv[0] < 0.5: return float(forces[0])
    for i in range(1, len(forces)):
        if surv[i] < 0.5:
            a, b = surv[i - 1], surv[i]; return float(forces[i - 1] + (forces[i] - forces[i - 1]) * (a - 0.5) / max(a - b, 1e-9))
    return float(forces[-1])


def score(m, base=None):
    """0..1, higher is better. Gate: clean survival must be >= 95 % (else 0).
    push    (weight .5 for walk / .6 for stand): mean survival over the push forces
    upright (weight .2 walk / .4 stand): clip(1.5 - tilt_mean / 10 deg, 0, 1)   (<=5 deg -> 1.0, 10 deg -> 0.5, >=15 deg -> 0)
    dist    (weight .3, walk only): clip(x_mean / x_target, 0, 1)   (x_target = the distance the forward command asks for;
            walk_ref uses the zero-residual reference distance instead)
    The upright reference is deliberately absolute: the zero-action baseline stands almost perfectly still (tilt ~0.1 deg),
    so using its tilt made the upright term 0 for every policy that actually moves - standing still then beat walking.
    `base` = evaluation of the zero-action baseline (same task); it is still used for walk_ref's distance."""
    c, p = m['clean'], m['push']
    if str(m.get('task', '')).startswith('getup'):
        # get-up tasks: success = standing (tilt < 20 deg, torso > 0.19 m) during the last 0.5 s.  No baseline needed (absolute measure).
        # 0.5 success rate + 0.2 progress (final tilt / height, partial credit when it does not make it) + 0.3 push survival after standing
        prog = 0.5 * clip(1 - c['tilt_mean'] / 90.0, 0, 1) + 0.5 * clip(c.get('z_final', 0) / 0.2, 0, 1)
        return float(0.5 * c['survive'] + 0.2 * prog + 0.3 * p['mean'])
    if c['survive'] < 0.95: return 0.0
    upright = clip(1.5 - c['tilt_mean'] / 10.0, 0, 1)
    task = m.get('task')
    if task == 'walk':
        parts = [(0.5, p['mean']), (0.2, upright)]
        if c.get('x_target'):   # velocity walk: fraction of the distance the forward command asks for
            parts.append((0.3, clip(c['x_mean'] / c['x_target'], 0, 1)))
        return float(sum(w * v for w, v in parts) / sum(w for w, _ in parts))
    if task == 'walk_ref':
        bx = ((base or {}).get('clean') or {}).get('x_mean') or 0.27
        return float(0.5 * p['mean'] + 0.2 * upright + 0.3 * clip(c['x_mean'] / bx, 0, 1))
    return float(0.6 * p['mean'] + 0.4 * upright)   # stand: no distance term
