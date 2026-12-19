"""
Training-data generation for the neural network, on all CPU cores
=================================================================

Labelling a joint vector with the Cosserat model takes ~0.1 s, so the samples
are generated in chunks on the shared pool of worker processes (core.parallel).

Every chunk has its own random stream derived from (seed, chunk index), so the
result depends only on the seed, not on the number of workers.

This module imports only numpy / scipy / numba (no torch, no GUI), so the
worker processes start quickly.
"""
from __future__ import annotations

import numpy as np

from core import parallel
from core.ctr_model import ConcentricTubeRobot, STABILITY_WARN

MM = 1e3
CHUNK = 10          # samples per task (~1.5 s with loads): many tasks keep every core
                    # busy and Stop reacts quickly. Fixed, so results do not depend on
                    # the number of workers.


def label_by_continuation(model: ConcentricTubeRobot, q: np.ndarray, steps: int = 6):
    """Forward kinematics that picks a well-defined solution branch.

    Starting from the aligned configuration (all relative rotations 0, unique
    solution), the relative rotations are turned to their target values along the
    shortest way in `steps` steps, warm-starting each solve from the previous one.
    This mimics how the actuators reach q and gives one consistent label per q
    even where the model has several equilibria.
    """
    n = model.n
    a0 = q[n]
    rel = (q[n:] - a0 + np.pi) % (2 * np.pi) - np.pi
    uz = np.zeros(n)
    qk = q.copy()
    for k in range(steps):
        qk[n:] = a0 + rel * (k / steps)
        st = model.forward(qk, uz_guess=uz)
        if st.converged:
            uz = st.info["uz0"]
    qk[n:] = a0 + rel
    return model.forward(qk, uz_guess=uz, with_stability=True)


def generate_chunk(model: ConcentricTubeRobot, size: int, seed: int, index: int,
                   exclude_snap: bool = True):
    """`size` labelled samples from the random stream (seed, index).
    Returns (X, P, D, S) arrays (fewer rows if too many samples were rejected)."""
    rng = np.random.default_rng([seed, index])
    X, P, D, S = [], [], [], []
    tries = 0
    while len(X) < size and tries < 5 * size:
        tries += 1
        q = model.random_q(rng)
        st = label_by_continuation(model, q)
        if not st.converged or not np.isfinite(st.stability):
            continue
        if exclude_snap and st.stability < STABILITY_WARN:
            continue
        X.append(model.q_to_x(q))
        P.append(st.tip_pos * MM)
        D.append(st.tip_R[:, 2])
        S.append(st.stability)
    return (np.array(X).reshape(-1, 2 * model.n), np.array(P).reshape(-1, 3),
            np.array(D).reshape(-1, 3), np.array(S))


def generate(model: ConcentricTubeRobot, n: int, exclude_snap: bool = True, seed: int = 0,
             workers: int | None = None, progress=None, stop=None):
    """n samples as (X, P, D, S), computed on the shared process pool
    (core.parallel; workers = 1 forces this process, other values are ignored here:
    set the pool size with parallel.set_workers).
    progress(done, n) after every chunk; stop() -> True returns what is done so far."""
    sizes = [min(CHUNK, n - k) for k in range(0, n, CHUNK)]
    tasks = [(model, size, seed, i, exclude_snap) for i, size in enumerate(sizes)]
    done = [0]

    def on_result(_i, part):
        done[0] += len(part[0])
        if progress is not None:
            progress(done[0], n)

    if workers == 1:
        parts = []
        for t in tasks:
            parts.append(generate_chunk(*t))
            on_result(0, parts[-1])
            if stop is not None and stop():
                break
    else:
        parts = parallel.run_tasks(generate_chunk, tasks, on_result, stop)
    parts = [p for p in parts if p is not None]     # chunk order, independent of timing
    if not parts:
        k = 2 * model.n
        return np.zeros((0, k)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(4))


# ----------------------------------------------------------------------------
# Workspace sampling
# ----------------------------------------------------------------------------
WS_CHUNK = 200      # free model ~1-2 ms per sample, loaded ~20 ms


def workspace_chunk(model: ConcentricTubeRobot, size: int, seed: int, index: int,
                    q_fixed_alpha: np.ndarray | None = None):
    """FK of `size` random joint vectors (only translations random if q_fixed_alpha
    is given). Returns (tip positions mm (k,3), tip angle from +z deg (k,), S (k,))
    for the converged samples."""
    rng = np.random.default_rng([seed, index])
    n = model.n
    P, T, S = [], [], []
    for _ in range(size):
        q = model.random_q(rng)
        if q_fixed_alpha is not None:
            q[n:] = q_fixed_alpha
        st = model.forward(q, with_stability=True)
        if st.converged:
            P.append(st.tip_pos * MM)
            T.append(np.degrees(np.arccos(np.clip(st.tip_R[2, 2], -1, 1))))
            S.append(st.stability)
    return np.array(P).reshape(-1, 3), np.array(T), np.array(S)


def workspace(model: ConcentricTubeRobot, n: int, seed: int,
              q_fixed_alpha: np.ndarray | None = None, on_part=None, stop=None):
    """n workspace samples on the shared process pool. on_part(P, T, S) receives each
    finished chunk (in the calling thread); returns the number of samples evaluated."""
    sizes = [min(WS_CHUNK, n - k) for k in range(0, n, WS_CHUNK)]
    done = [0]

    def got(i, part):
        done[0] += sizes[i]
        if on_part is not None:
            on_part(*part)

    parallel.run_tasks(workspace_chunk,
                       [(model, s, seed, i, q_fixed_alpha) for i, s in enumerate(sizes)],
                       on_result=got, stop=stop)
    return done[0]
