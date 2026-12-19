"""
Concentric Tube Robot - inverse kinematics
==========================================

Given a desired tip pose, find joints q = [beta1..3, alpha1..3].

Supported task types
--------------------
- position only                     (3 constraints, 3 redundant DOF)
- position + tip direction          (5 constraints, 1 redundant DOF)
      the tip z-axis must point along `target_dir`
- full pose: position + orientation (6 constraints, no redundancy)
      the tip frame (attached to the inner tube's material frame, i.e. it also
      includes the roll about the tip axis) must match `target_R`

Method: bounded nonlinear least squares (scipy.optimize.least_squares,
trust-region reflective) with a finite-difference Jacobian of the full
Cosserat model.
- Joint limits are satisfied exactly through the box parameterisation x <-> q
  (see ConcentricTubeRobot.x_to_q).
- Optional regularisation toward the previous solution keeps trajectories
  smooth and resolves redundancy.
- Automatic random restarts if the solve does not converge.

jacobian() also provides the numerical tip Jacobian for resolved-rate control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from core.ctr_model import ConcentricTubeRobot, CTRState


# ----------------------------------------------------------------------------
# Angle helpers
# ----------------------------------------------------------------------------
def direction_from_angles(theta_deg: float, phi_deg: float) -> np.ndarray:
    """Unit direction from spherical angles.
    theta : angle from the +z axis (0 = straight up) in degrees
    phi   : azimuth in the x-y plane, measured from +x toward +y, in degrees
    """
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    return np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])


def angles_from_direction(d: np.ndarray) -> tuple[float, float]:
    """Inverse of direction_from_angles -> (theta_deg, phi_deg)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    theta = math.degrees(math.acos(np.clip(d[2], -1.0, 1.0)))
    phi = math.degrees(math.atan2(d[1], d[0]))
    return theta, phi


def rotation_from_euler(rz_deg: float, ry_deg: float, rx_deg: float) -> np.ndarray:
    """Rotation matrix from intrinsic Z-Y-X Euler angles (yaw, pitch, roll) in degrees."""
    return Rotation.from_euler("ZYX", [rz_deg, ry_deg, rx_deg], degrees=True).as_matrix()


def euler_from_rotation(R: np.ndarray) -> np.ndarray:
    """Intrinsic Z-Y-X Euler angles (deg) of a rotation matrix."""
    return Rotation.from_matrix(R).as_euler("ZYX", degrees=True)


def direction_error(R_tip: np.ndarray, target_dir: np.ndarray) -> float:
    """Angle (rad) between the tip z-axis and the target direction."""
    return float(math.acos(np.clip(R_tip[:, 2] @ target_dir, -1.0, 1.0)))


def orientation_error(R_tip: np.ndarray, target_R: np.ndarray) -> float:
    """Geodesic angle (rad) between the tip frame and the target frame."""
    return float(np.linalg.norm(Rotation.from_matrix(target_R.T @ R_tip).as_rotvec()))


# ----------------------------------------------------------------------------
# IK
# ----------------------------------------------------------------------------
@dataclass
class IKResult:
    q: np.ndarray
    error: float          # position error (m)
    angle_error: float    # orientation / direction error (rad), 0 if not requested
    success: bool
    nfev: int
    restarts: int
    state: CTRState


def jacobian(model: ConcentricTubeRobot, q: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Numerical tip-position Jacobian (3 x 2n), central differences."""
    q = np.asarray(q, float)
    J = np.zeros((3, q.size))
    for k in range(q.size):
        dq = np.zeros_like(q)
        dq[k] = h
        J[:, k] = (model.tip(q + dq) - model.tip(q - dq)) / (2 * h)
    return J


def inverse_kinematics(model: ConcentricTubeRobot, target: np.ndarray,
                       q0: np.ndarray | None = None,
                       target_dir: np.ndarray | None = None,
                       target_R: np.ndarray | None = None,
                       tol: float = 1e-4, ang_tol: float = math.radians(0.1),
                       ang_weight: float = 50.0, reg: float = 1e-3,
                       max_restarts: int = 10,
                       rng: np.random.Generator | None = None,
                       min_stability: float | None = None,
                       stab_weight: float = 200.0) -> IKResult:
    """
    target     : desired tip position (m)
    q0         : initial guess (default: home)
    target_dir : (optional) desired tip direction, unit vector (tip z-axis)
    target_R   : (optional) desired full tip orientation, 3x3 rotation matrix
                 (overrides target_dir)
    tol        : position tolerance (m), default 0.1 mm
    ang_tol    : angular tolerance (rad), default 0.1 deg
    ang_weight : weight of angular error in mm per rad
    reg        : regularisation weight toward q0 (0 disables it)
    min_stability : (optional) require stability measure S >= this value
                    (avoids configurations close to snapping, see ctr_model)
    stab_weight   : penalty weight of the stability constraint (mm per unit S)
    """
    target = np.asarray(target, float)
    rng = rng if rng is not None else np.random.default_rng(0)
    q0 = model.home() if q0 is None else model.project(q0)
    lo, hi = model.x_bounds()
    x_ref = model.q_to_x(q0)
    # characteristic length of each x component (t_i dimensionless, beta m, alpha rad)
    scale = np.concatenate([model.L[:-1] - model.L[1:], [1.0], np.full(model.n, 0.02)])

    if target_R is not None:
        target_R = Rotation.from_matrix(np.asarray(target_R, float)).as_matrix()
        target_dir = None
    elif target_dir is not None:
        target_dir = np.asarray(target_dir, float)
        target_dir = target_dir / np.linalg.norm(target_dir)

    def ang_err(st):
        if target_R is not None:
            return orientation_error(st.tip_R, target_R)
        if target_dir is not None:
            return direction_error(st.tip_R, target_dir)
        return 0.0

    def make_fun(w_reg):
        def fun(x):
            st = model.forward(model.x_to_q(x), with_stability=use_stab)
            r = [(st.tip_pos - target) * 1e3]  # mm
            if target_R is not None:
                rv = Rotation.from_matrix(target_R.T @ st.tip_R).as_rotvec()
                r.append(rv * ang_weight)
            elif target_dir is not None:
                r.append((st.tip_R[:, 2] - target_dir) * ang_weight)
            if use_stab:
                S = st.stability if np.isfinite(st.stability) else -1.0
                r.append([stab_weight * max(0.0, min_stability - S)])
            if w_reg > 0:
                r.append(w_reg * (x - x_ref) * scale * 1e3)
            return np.concatenate(r)
        return fun

    use_stab = min_stability is not None

    def stab_ok(st):
        return (not use_stab) or (np.isfinite(st.stability)
                                  and st.stability >= min_stability - 1e-3)

    fun_reg, fun_task = make_fun(reg), make_fun(0.0)
    ls_opts = dict(bounds=(lo, hi), method="trf", diff_step=1e-7,
                   xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=300)

    def clip_x(x):
        eps = 1e-9
        return np.clip(x, lo + eps, hi - eps)

    def cost(err, aerr):  # for picking the best attempt
        return err * 1e3 + aerr * ang_weight

    best = None
    total_fev = 0
    x_start = clip_x(x_ref)
    restarts = 0
    # When tracking (reg > 0) the first restarts stay near q0 to keep continuity;
    # for one-off solves all restarts are global.
    n_local = max_restarts // 2 if reg > 0 else 0
    for attempt in range(max_restarts + 1):
        x_sol = x_start
        if reg > 0:
            # stage 1: task + pull toward q0 (stays on the same solution branch)
            sol = least_squares(fun_reg, x_sol, **ls_opts)
            total_fev += sol.nfev
            x_sol = sol.x
        # stage 2: polish on the task alone (removes the regularisation bias)
        sol = least_squares(fun_task, clip_x(x_sol), **ls_opts)
        total_fev += sol.nfev
        q = model.x_to_q(sol.x)
        st = model.forward(q, with_stability=True)
        err = float(np.linalg.norm(st.tip_pos - target))
        aerr = ang_err(st)
        c = cost(err, aerr) + (0.0 if stab_ok(st) else 1e3)
        if best is None or c < best[4]:
            best = (q, err, aerr, st, c)
        if err < tol and aerr < ang_tol and st.converged and stab_ok(st):
            break
        restarts += 1
        if attempt < n_local:
            # local restart: perturb q0, spread grows with each attempt
            spread = 0.15 * (attempt + 1)
            x_start = x_ref + rng.normal(0, spread, x_ref.size) * np.concatenate(
                [np.ones(model.n - 1), [0.05], np.full(model.n, 2.0)])
            x_start = clip_x(x_start)
        else:
            x_start = clip_x(model.q_to_x(model.random_q(rng)))
            if target_R is None and target_dir is None:
                x_start[model.n:] = x_ref[model.n:] + rng.normal(0, 1.0, model.n)

    q, err, aerr, st, _ = best
    q = q.copy()
    q[model.n:] = (q[model.n:] + np.pi) % (2 * np.pi) - np.pi  # wrap alpha to [-pi, pi)
    return IKResult(q=q, error=err, angle_error=aerr,
                    success=err < tol and aerr < ang_tol and st.converged and stab_ok(st),
                    nfev=total_fev, restarts=restarts, state=st)


def track_step(model: ConcentricTubeRobot, p_prev: np.ndarray, p: np.ndarray,
               q_prev: np.ndarray, target_dir: np.ndarray | None = None,
               depth: int = 3, reg: float = 1e-2, max_restarts: int = 6,
               min_stability: float | None = None) -> IKResult:
    """One trajectory step that stays on the current solution branch.

    1. Solve from q_prev without restarts.
    2. If that fails, split the step p_prev -> p in half and solve the halves
       one after the other (recursively, up to `depth` times).
    3. Only if this continuation also fails, fall back to random restarts
       (which may jump to another configuration).
    """
    def local(pa, pb, q0, d):
        res = inverse_kinematics(model, pb, q0=q0, target_dir=target_dir,
                                 reg=reg, max_restarts=0, min_stability=min_stability)
        if res.success or d == 0:
            return res
        mid = 0.5 * (pa + pb)
        r1 = local(pa, mid, q0, d - 1)
        if not r1.success:
            return res if res.error <= r1.error else r1
        return local(mid, pb, r1.q, d - 1)

    res = local(np.asarray(p_prev, float), np.asarray(p, float), q_prev, depth)
    if res.success or max_restarts == 0:
        return res
    fallback = inverse_kinematics(model, p, q0=q_prev, target_dir=target_dir,
                                  reg=reg, max_restarts=max_restarts,
                                  min_stability=min_stability)
    return fallback if fallback.success or fallback.error < res.error else res


def solve_trajectory(model: ConcentricTubeRobot, targets: np.ndarray,
                     q0: np.ndarray | None = None, dirs: np.ndarray | None = None,
                     rots: np.ndarray | None = None, verbose: bool = True, **kw):
    """Solve a sequence of targets with warm starting. Returns list[IKResult].
    dirs : optional (N,3) tip directions;  rots : optional (N,3,3) orientations.
    """
    q = model.home() if q0 is None else q0
    results = []
    for k, p in enumerate(targets):
        res = inverse_kinematics(model, p, q0=q,
                                 target_dir=None if dirs is None else dirs[k],
                                 target_R=None if rots is None else rots[k], **kw)
        results.append(res)
        q = res.q
        if verbose:
            print(f"  [{k + 1:3d}/{len(targets)}] pos err = {res.error * 1e3:7.4f} mm  "
                  f"ang err = {math.degrees(res.angle_error):6.3f} deg  "
                  f"{'OK' if res.success else 'FAIL'}  (nfev={res.nfev})", flush=True)
    return results
