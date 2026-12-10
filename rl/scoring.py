"""Pure-python scoring of an evaluation result (see rl/evaluate.py); shared by evaluate.py and autoloop.py."""


WALK_GATE = 0.5   # velocity walk: the score is multiplied by clip(x_mean / (WALK_GATE * x_target), 0, 1) - at least half of the commanded distance for full credit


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
    gate    (walk only, WALK_GATE): the whole score is multiplied by clip(x_mean / (0.5 x_target), 0, 1).  Before it a walk policy that just stood still scored ~0.34 (push + upright),
            so the auto loop selected standing-still policies.
    seq     (walk_lib, when m['seq'] exists): push .25, upright .10, dist .15, sequence survival .30 (half: fraction of episodes that finish the whole sequence, half: fraction of the steps survived - a late fall is still a fall), segment speed accuracy .20 (replaces the weights above)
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
    if task in ('walk', 'walk_lib'):   # walk_lib = command-selected reference library: same score, x_target = distance of the nominal forward command
        parts = [(0.5, p['mean']), (0.2, upright)]
        if c.get('x_target'):   # velocity walk: fraction of the distance the forward command asks for
            parts.append((0.3, clip(c['x_mean'] / c['x_target'], 0, 1)))
        sq = m.get('seq') if task == 'walk_lib' else None
        if sq:   # walk_lib: the command SEQUENCE (every entry once, switches in between) decides as much as the single forward run: survival of the whole sequence + how close each segment is to its nominal speed
            parts = [(0.25, p['mean']), (0.10, upright), (0.15, clip(c['x_mean'] / c['x_target'], 0, 1)) if c.get('x_target') else (0.15, 0.0), (0.30, 0.5 * sq['survive_full'] + 0.5 * sq['survive_frac']), (0.20, sq['speed'])]
        sc = float(sum(w * v for w, v in parts) / sum(w for w, _ in parts))
        if c.get('x_target'): sc *= clip(c['x_mean'] / (WALK_GATE * c['x_target']), 0, 1)   # walking gate: a policy that only stands (push survival + upright = 0.7 of the sum) scores 0
        return sc
    if task == 'walk_ref':
        bx = ((base or {}).get('clean') or {}).get('x_mean') or 0.27
        return float(0.5 * p['mean'] + 0.2 * upright + 0.3 * clip(c['x_mean'] / bx, 0, 1))
    return float(0.6 * p['mean'] + 0.4 * upright)   # stand: no distance term
