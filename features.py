"""Motion primitives and training-set normalization."""
import numpy as np

from config import CFG, DT, HISTORY


def causal_sg_smooth(h, win=5, poly=2):
    """Fit the first window for its leading frames, then evaluate at the right edge."""
    if win <= 0:
        return h
    if not 0 <= poly < win <= h.shape[1]:
        raise ValueError('Expected 0 <= poly < win <= history length')
    u = np.arange(1 - win, 1, dtype=np.float64)
    w = np.linalg.pinv(np.vander(u, N=poly + 1, increasing=True))[0]
    out = h.astype(np.float64)
    for t in range(win - 1, h.shape[1]):
        out[:, t] = np.tensordot(w, h[:, t - win + 1:t + 1], axes=(0, 1))
    if win > 1:
        a = np.vander(np.arange(win, dtype=np.float64), N=poly + 1, increasing=True)
        projection = a @ np.linalg.pinv(a)
        for t in range(win - 1):
            out[:, t] = np.tensordot(projection[t], h[:, :win], axes=(0, 1))
    return out.astype(np.float32)


def _plane_curvatures(x, dt):
    # XY, YZ, XZ use float64 coordinates for the zero-filled axis.
    planes = []
    for axis in (2, 0, 1):
        p = x.astype(np.float64)
        p[:, :, axis] = 0
        v = np.gradient(p, axis=0) / dt
        a = np.gradient(v, axis=0) / dt
        c = np.linalg.norm(np.cross(v, a), axis=2) / np.maximum(
            np.linalg.norm(v, axis=2) ** 3, 1e-8)
        planes.append(np.nan_to_num(c, nan=0., posinf=1., neginf=0.))
    return np.stack(planes, axis=-1)


def compute_features_enhanced_32d(trajectory, dt=DT):
    """Time-major input (T, agents, 3). Preserve the distinct speed denominators."""
    x = trajectory
    v = np.gradient(x, axis=0) / dt
    a = np.gradient(v, axis=0) / dt
    jerk = np.gradient(a, axis=0) / dt
    speed = np.linalg.norm(v, axis=2, keepdims=True) + 1e-8
    direction = v / speed
    tangent = np.sum(a * direction, axis=2, keepdims=True)
    perpendicular = a - tangent * direction
    normal = np.linalg.norm(perpendicular, axis=2, keepdims=True)
    speed_sq = np.sum(v ** 2, axis=2, keepdims=True) + 1e-8
    cross = np.cross(v, a)
    omega = np.linalg.norm(cross, axis=2, keepdims=True) / speed_sq
    omega = np.clip(np.nan_to_num(omega, nan=0., posinf=0., neginf=0.), -2., 2.)
    jerk_mag = np.linalg.norm(jerk, axis=2, keepdims=True)
    jerk_mag = np.clip(np.nan_to_num(jerk_mag, nan=0., posinf=1., neginf=0.), 0., 2.)

    differences = []
    for order in (1, 2, 3):
        diff = np.diff(x, n=order, axis=0) / (dt * order)
        differences.append(np.vstack([diff, np.tile(diff[-1:], (order, 1, 1))]))
    curvature = normal / (speed ** 2)
    safe = np.nan_to_num(curvature, nan=0., posinf=0., neginf=0.)
    sigmoid = 1. / (1. + np.exp(-safe))
    base = np.concatenate([x, np.nan_to_num(direction), np.nan_to_num(speed),
                           np.nan_to_num(tangent), np.nan_to_num(normal), omega,
                           jerk_mag, *differences, sigmoid, _plane_curvatures(x, dt)],
                          axis=-1).astype(np.float32)

    unit = v / (np.sqrt(speed_sq) + 1e-8)
    k_vec = (a - np.sum(a * unit, axis=2, keepdims=True) * unit) / speed_sq
    omega_vec = cross / speed_sq
    vectors = [np.clip(np.nan_to_num(z, nan=0., posinf=0., neginf=0.), -10., 10.)
               for z in (k_vec, omega_vec)]
    rate = np.gradient(curvature, axis=0) / dt
    jerk_perp = jerk - np.sum(jerk * direction, axis=2, keepdims=True) * direction
    transverse = np.linalg.norm(jerk_perp, axis=2, keepdims=True) / (speed ** 2 + 1e-8)
    rates = np.concatenate([rate, transverse], axis=-1).astype(np.float32)
    rates = np.clip(np.nan_to_num(rates, nan=0., posinf=0., neginf=0.), -5., 5.)
    return np.concatenate([base, *vectors, rates], axis=-1).astype(np.float32)


def raw_features(history):
    b, t, n, xyz = history.shape
    if (t, xyz) != (HISTORY, 3):
        raise ValueError(history.shape)
    x = history.transpose(1, 0, 2, 3).reshape(t, b * n, xyz)
    f = compute_features_enhanced_32d(x)
    return f.reshape(t, b, n, CFG.dim).transpose(1, 0, 2, 3)


def normalize(features, stats):
    mean, sd, lo, hi = [np.asarray(stats[k], np.float32)
                        for k in ('mean', 'std', 'clip_lower', 'clip_upper')]
    return np.clip((np.clip(features, lo, hi) - mean) / np.where(sd < 1e-8, 1., sd),
                   -5, 5).astype(np.float32)
