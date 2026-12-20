"""
Concentric Tube Robot (CTR) - forward kinematics
=================================================

Torsionally compliant Cosserat-rod model (Rucker et al. 2010 / Dupont et al. 2010)
for the load-free case, solved as a boundary value problem with a shooting method.

With `loads=Loads(...)` the full Cosserat model with external loads is used instead
(Rucker, Jones & Webster 2010): gravity on all tubes and a tip force / moment, with
the internal force and moment as extra states and 5 more shooting unknowns (see
"Model with external loads" below). With zero loads it gives the same result as the
load-free model (the total moment is then zero along the whole robot).

Conventions
-----------
- Tube index 0 = innermost (longest, reaches the tip); n-1 = outermost.
- Arc length s is measured from the base plate (s = 0) toward the distal end.
- Joint vector q = [beta_0..beta_{n-1}, alpha_0..alpha_{n-1}]
    beta_i  : translation of tube i (m); its proximal end is at s = beta_i (beta_i <= 0)
    alpha_i : rotation of tube i at its actuator (rad)
- Tube i occupies s in [0, d_i] with d_i = beta_i + L_i.
  Its pre-curved section is the distal part s in [d_i - Lc_i, d_i] with
  precurvature u*_i = [kappa_i, 0, 0] (straight elsewhere).
- Rotation convention: at alpha_i = 0 tube i bends toward the direction
  ZERO_BEND_DEG in the base x-y plane (0 = +x); increasing alpha rotates it
  counterclockwise about +z (90 deg -> +y). Internally the model angle is
  alpha_i + ALPHA_OFFSET, because u* = [kappa, 0, 0] alone bends toward -y.

Governing equations (where tube i is present, theta_i = psi_i - psi_0)
---------------------------------------------------------------------
  u_0xy  = (sum k_ib)^-1 * sum k_ib * Rz(theta_i) * u*_ixy
  u_ixy  = Rz(theta_i)^T * u_0xy
  psi_i' = u_iz
  u_iz'  = (k_ib / k_it) * (u_ix * u*_iy - u_iy * u*_ix)
  p'     = R e3
  R'     = R * hat(u_0)
Boundary conditions
  base   : psi_i(0) = alpha_i - beta_i * u_iz(0)   (twist of the straight transmission)
  distal : u_iz(d_i) = 0                            (free end, zero torsional moment)
The unknown initial torsions u_iz(0) are found by shooting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root

try:
    from numba import njit as _numba_njit

    def njit(*args, **kwargs):
        """numba.njit that releases the GIL (nogil=True), so a solve running in a
        background thread does not freeze the GUI thread."""
        kwargs.setdefault("nogil", True)
        if args and callable(args[0]):
            return _numba_njit(**kwargs)(args[0])
        return _numba_njit(*args, **kwargs)
except ImportError:  # still works without numba, just slower
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


# ----------------------------------------------------------------------------
# Tube parameters
# ----------------------------------------------------------------------------

# Bending direction of a tube at alpha = 0, measured counterclockwise from +x (deg).
ZERO_BEND_DEG = 0.0
ALPHA_OFFSET = math.radians(ZERO_BEND_DEG + 90.0)

@dataclass
class Tube:
    name: str
    length: float          # total length L (m)
    curved_length: float   # distal pre-curved length Lc (m)
    kappa: float           # precurvature (1/m)
    od: float              # outer diameter (m)
    id: float              # inner diameter (m)
    E: float = 58e9        # Young's modulus (Nitinol ~ 58 GPa)
    nu: float = 0.33       # Poisson's ratio

    @property
    def I(self) -> float:
        return math.pi * (self.od ** 4 - self.id ** 4) / 64.0

    @property
    def J(self) -> float:
        return 2.0 * self.I

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def kb(self) -> float:  # bending stiffness EI
        return self.E * self.I

    @property
    def kt(self) -> float:  # torsional stiffness GJ
        return self.G * self.J


def default_tubes() -> list[Tube]:
    """Example three-tube set (inner -> outer)."""
    return [
        Tube("Tube 1 (inner)",  length=0.420, curved_length=0.100, kappa=1 / 0.090,
             od=0.90e-3, id=0.60e-3),
        Tube("Tube 2 (middle)", length=0.300, curved_length=0.080, kappa=1 / 0.120,
             od=1.50e-3, id=1.10e-3),
        Tube("Tube 3 (outer)",  length=0.200, curved_length=0.060, kappa=1 / 0.200,
             od=2.20e-3, id=1.70e-3),
    ]


# ----------------------------------------------------------------------------
# Numerical core (numba-accelerated, allocation-free inner loops)
# ----------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _bending(y, n, g, present, kx, kb):
    """Backbone bending curvature (u_x, u_y) in the tube-0 frame."""
    psi0 = y[0]
    K = 0.0
    sx = 0.0
    sy = 0.0
    for i in range(n):
        if present[g, i]:
            th = y[i] - psi0
            K += kb[i]
            sx += kb[i] * math.cos(th) * kx[g, i]
            sy += kb[i] * math.sin(th) * kx[g, i]
    return sx / K, sy / K


@njit(cache=True, inline="always")
def _torsion_into(y, dy, n, g, present, kx, kb, kt, ux, uy):
    psi0 = y[0]
    for i in range(n):
        if present[g, i]:
            th = y[i] - psi0
            uiy = -math.sin(th) * ux + math.cos(th) * uy
            dy[i] = y[n + i]                                   # psi_i'
            dy[n + i] = -(kb[i] / kt[i]) * uiy * kx[g, i]      # u_iz'
        else:
            dy[i] = 0.0
            dy[n + i] = 0.0


@njit(cache=True)
def _deriv_full_into(y, dy, n, g, present, kx, kb, kt):
    ux, uy = _bending(y, n, g, present, kx, kb)
    _torsion_into(y, dy, n, g, present, kx, kb, kt, ux, uy)
    uz = y[n]
    o = 2 * n
    # p' = R e3   (R stored row-major in y[o+3 : o+12])
    dy[o + 0] = y[o + 3 + 2]
    dy[o + 1] = y[o + 3 + 5]
    dy[o + 2] = y[o + 3 + 8]
    # R' = R hat(u)
    for r in range(3):
        a = y[o + 3 + 3 * r]
        b = y[o + 3 + 3 * r + 1]
        c = y[o + 3 + 3 * r + 2]
        dy[o + 3 + 3 * r + 0] = b * uz - c * uy
        dy[o + 3 + 3 * r + 1] = -a * uz + c * ux
        dy[o + 3 + 3 * r + 2] = a * uy - b * ux


@njit(cache=True)
def _deriv_torsion_into(y, dy, n, g, present, kx, kb, kt):
    ux, uy = _bending(y, n, g, present, kx, kb)
    _torsion_into(y, dy, n, g, present, kx, kb, kt, ux, uy)


@njit(cache=True)
def _integrate(y0, s, seg_id, present, kx, kb, kt, n):
    """Fixed-step RK4 integration of the full state along the backbone."""
    N = s.shape[0]
    m = y0.shape[0]
    Y = np.empty((N, m))
    y = y0.copy()
    k1 = np.empty(m)
    k2 = np.empty(m)
    k3 = np.empty(m)
    k4 = np.empty(m)
    yt = np.empty(m)
    Y[0] = y
    for k in range(N - 1):
        h = s[k + 1] - s[k]
        g = seg_id[k]
        _deriv_full_into(y, k1, n, g, present, kx, kb, kt)
        for j in range(m):
            yt[j] = y[j] + 0.5 * h * k1[j]
        _deriv_full_into(yt, k2, n, g, present, kx, kb, kt)
        for j in range(m):
            yt[j] = y[j] + 0.5 * h * k2[j]
        _deriv_full_into(yt, k3, n, g, present, kx, kb, kt)
        for j in range(m):
            yt[j] = y[j] + h * k3[j]
        _deriv_full_into(yt, k4, n, g, present, kx, kb, kt)
        for j in range(m):
            y[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        Y[k + 1] = y
    return Y


@njit(cache=True)
def _shoot_residual(uz0, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx):
    """Integrate only the torsion states [psi, u_z] from the base and
    return u_iz at each tube's distal end (the BVP residual)."""
    m = 2 * n
    y = np.empty(m)
    for i in range(n):
        y[i] = alpha[i] - beta[i] * uz0[i]
        y[n + i] = uz0[i]
    k1 = np.empty(m)
    k2 = np.empty(m)
    k3 = np.empty(m)
    k4 = np.empty(m)
    yt = np.empty(m)
    res = np.zeros(n)
    last = 0
    for i in range(n):
        if end_idx[i] > last:
            last = end_idx[i]
    for k in range(last):
        h = s[k + 1] - s[k]
        g = seg_id[k]
        _deriv_torsion_into(y, k1, n, g, present, kx, kb, kt)
        for j in range(m):
            yt[j] = y[j] + 0.5 * h * k1[j]
        _deriv_torsion_into(yt, k2, n, g, present, kx, kb, kt)
        for j in range(m):
            yt[j] = y[j] + 0.5 * h * k2[j]
        _deriv_torsion_into(yt, k3, n, g, present, kx, kb, kt)
        for j in range(m):
            yt[j] = y[j] + h * k3[j]
        _deriv_torsion_into(yt, k4, n, g, present, kx, kb, kt)
        for j in range(m):
            y[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        for i in range(n):
            if end_idx[i] == k + 1:
                res[i] = y[n + i]
    return res


@njit(cache=True)
def _solve_shooting(uz_guess, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx,
                    tol, max_iter):
    """Damped Newton method with a finite-difference Jacobian (all inside numba)."""
    x = uz_guess.copy()
    r = _shoot_residual(x, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx)
    rn = np.max(np.abs(r))
    J = np.empty((n, n))
    for _ in range(max_iter):
        if rn < tol:
            break
        for j in range(n):
            hj = 1e-7 * (1.0 + abs(x[j]))
            xp = x.copy()
            xp[j] += hj
            rp = _shoot_residual(xp, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx)
            for i in range(n):
                J[i, j] = (rp[i] - r[i]) / hj
        dx = np.linalg.lstsq(J, -r)[0]
        lam = 1.0
        improved = False
        for _ls in range(12):  # backtracking line search
            xt = x + lam * dx
            rt = _shoot_residual(xt, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx)
            rtn = np.max(np.abs(rt))
            if rtn < rn:
                x, r, rn = xt, rt, rtn
                improved = True
                break
            lam *= 0.5
        if not improved:
            break
    return x, rn


@njit(cache=True)
def _shoot_jacobian(uz0, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx):
    """d(u_z at tube ends) / d(u_z at base): Jacobian of the shooting residual."""
    r0 = _shoot_residual(uz0, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx)
    J = np.empty((n, n))
    for j in range(n):
        hj = 1e-6 * (1.0 + abs(uz0[j]))
        xp = uz0.copy()
        xp[j] += hj
        rp = _shoot_residual(xp, alpha, beta, s, seg_id, present, kx, kb, kt, n, end_idx)
        for i in range(n):
            J[i, j] = (rp[i] - r0[i]) / hj
    return J


# ----------------------------------------------------------------------------
# Model with external loads (full Cosserat rod, Rucker, Jones & Webster 2010)
# ----------------------------------------------------------------------------
# State: [psi (n), u_z (n), p (3), R (9, row-major), m (3), nf (3)]
#   m  = internal moment, nf = internal force, both in the base frame.
#   u_0xy = (sum k_ib)^-1 * [ (R^T m)_xy + sum k_ib Rz(theta_i) u*_ixy ]
#   m' = -(R e3) x nf ,  nf' = -f   (f = distributed force, here the weight)
# Unknowns at s = 0: u_iz(0) (n), nf(0) (3), (R^T m)_xy(0) (2); the body-z part of
# m(0) is sum k_it u_iz(0). Tip (s = d_0): nf = F, m = M, k_0t u_0z = (R^T M)_z.
# Unknowns and residuals are scaled (curvature * L, force / F_s, moment / M_s).
# Rigid channel wall (contact), see Wall below.
#   wC (M,3) channel centerline, wR (M,) channel radius, segr (G,2) per grid segment:
#   outer radius of the outermost tube and wall stiffness k_g = (sum EI) / l0^4 there,
#   hint (1,) int64 = last nearest centerline segment,
#   wq = [scale, delta, entrance point (3), entrance tangent (3), exit point (3),
#         exit tangent (3), edge];  scale = 0: no wall.
# Penetration pen = |p - c| + r_tube - R  (c = nearest centerline point, R its radius).
# Force per unit length on the robot, toward the centerline: smoothed penalty
#   f = k pen^2 / (2 delta)  (0 < pen < delta),   k (pen - delta / 2)  (pen >= delta),
# k = scale * k_g.  With k_g ~ EI / l0^4 the "beam on an elastic foundation" length is
# l0 for every tube combination, which keeps the shooting problem well conditioned; the
# wall is then slightly compliant: penetration ~ (curvature mismatch) * l0^2.
@njit(cache=True, inline="always")
def _seg_d2(px, py, pz, wC, j):
    ax = wC[j, 0]
    ay = wC[j, 1]
    az = wC[j, 2]
    bx = wC[j + 1, 0] - ax
    by = wC[j + 1, 1] - ay
    bz = wC[j + 1, 2] - az
    L2 = bx * bx + by * by + bz * bz
    t = 0.0
    if L2 > 1e-30:
        t = ((px - ax) * bx + (py - ay) * by + (pz - az) * bz) / L2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    dx = px - (ax + t * bx)
    dy = py - (ay + t * by)
    dz = pz - (az + t * bz)
    return dx * dx + dy * dy + dz * dz, t, dx, dy, dz


@njit(cache=True)
def _wall_force(px, py, pz, rt, kw, wC, wR, wq, hint):
    """Contact force per unit length (fx, fy, fz) and penetration at point p."""
    if wq[0] <= 0.0:
        return 0.0, 0.0, 0.0, -1.0
    # outside the channel (behind the entrance or beyond the exit): no wall; the force
    # fades out over wq[14] past the entrance / exit plane (a rounded mouth)
    edge = wq[14]
    sb = (px - wq[2]) * wq[5] + (py - wq[3]) * wq[6] + (pz - wq[4]) * wq[7]
    se = (px - wq[8]) * wq[11] + (py - wq[9]) * wq[12] + (pz - wq[10]) * wq[13]
    if sb <= -edge or se >= edge:
        return 0.0, 0.0, 0.0, -1.0
    fade = 1.0
    if sb < 0.0:
        fade = 1.0 + sb / edge
    if se > 0.0:
        fade = min(fade, 1.0 - se / edge)
    M = wC.shape[0]
    j = hint[0]
    if j < 0 or j > M - 2:
        j = 0
    best, t, dx, dy, dz = _seg_d2(px, py, pz, wC, j)
    # search a window around the last nearest segment, move to the best one, repeat
    # (the centerline is sampled about every mm, so the window spans ~W mm)
    W = 12
    for _ in range(M):
        jb = j
        lo = j - W if j - W > 0 else 0
        hi = j + W if j + W < M - 2 else M - 2
        for jj in range(lo, hi + 1):
            if jj == j:
                continue
            d2, t2, ex, ey, ez = _seg_d2(px, py, pz, wC, jj)
            if d2 < best:
                jb = jj
                best, t, dx, dy, dz = d2, t2, ex, ey, ez
        if jb == j:
            break
        j = jb
    hint[0] = j
    d = math.sqrt(best)
    R = wR[j] + t * (wR[j + 1] - wR[j])
    pen = d + rt - R
    if pen <= 0.0 or d < 1e-12:
        return 0.0, 0.0, 0.0, pen
    k = wq[0] * kw * fade
    dl = wq[1]
    if pen < dl:
        fm = k * pen * pen / (2.0 * dl)
    else:
        fm = k * (pen - 0.5 * dl)
    return -fm * dx / d, -fm * dy / d, -fm * dz / d, pen


@njit(cache=True)
def _deriv_load_into(y, dy, n, g, present, kx, kb, kt, segf, segr, wC, wR, wq, hint):
    o = 2 * n
    mbx = 0.0
    mby = 0.0
    for r in range(3):
        mr = y[o + 12 + r]
        mbx += y[o + 3 + 3 * r] * mr
        mby += y[o + 3 + 3 * r + 1] * mr
    psi0 = y[0]
    K = 0.0
    sx = 0.0
    sy = 0.0
    for i in range(n):
        if present[g, i]:
            th = y[i] - psi0
            K += kb[i]
            sx += kb[i] * math.cos(th) * kx[g, i]
            sy += kb[i] * math.sin(th) * kx[g, i]
    ux = (mbx + sx) / K
    uy = (mby + sy) / K
    _torsion_into(y, dy, n, g, present, kx, kb, kt, ux, uy)
    uz = y[n]
    t0 = y[o + 3 + 2]
    t1 = y[o + 3 + 5]
    t2 = y[o + 3 + 8]
    dy[o + 0] = t0
    dy[o + 1] = t1
    dy[o + 2] = t2
    for r in range(3):
        a = y[o + 3 + 3 * r]
        b = y[o + 3 + 3 * r + 1]
        c = y[o + 3 + 3 * r + 2]
        dy[o + 3 + 3 * r + 0] = b * uz - c * uy
        dy[o + 3 + 3 * r + 1] = -a * uz + c * ux
        dy[o + 3 + 3 * r + 2] = a * uy - b * ux
    n0 = y[o + 15]
    n1 = y[o + 16]
    n2 = y[o + 17]
    dy[o + 12] = -(t1 * n2 - t2 * n1)
    dy[o + 13] = -(t2 * n0 - t0 * n2)
    dy[o + 14] = -(t0 * n1 - t1 * n0)
    fx, fy, fz, _pen = _wall_force(y[o], y[o + 1], y[o + 2], segr[g, 0], segr[g, 1], wC, wR,
                                   wq, hint)
    dy[o + 15] = -(segf[g, 0] + fx)
    dy[o + 16] = -(segf[g, 1] + fy)
    dy[o + 17] = -(segf[g, 2] + fz)


@njit(cache=True)
def _load_y0(x, alpha, beta, present0, kt, n, sc):
    """Initial state from the scaled unknowns x."""
    o = 2 * n
    y = np.zeros(o + 18)
    mz = 0.0
    for i in range(n):
        uz = x[i] / sc[0]
        y[i] = alpha[i] - beta[i] * uz
        y[n + i] = uz
        if present0[i]:
            mz += kt[i] * uz
    c = math.cos(y[0])
    s = math.sin(y[0])
    # R0 = Rz(psi_0)
    y[o + 3] = c
    y[o + 4] = -s
    y[o + 6] = s
    y[o + 7] = c
    y[o + 11] = 1.0
    mbx = x[n + 3] * sc[2]
    mby = x[n + 4] * sc[2]
    y[o + 12] = c * mbx - s * mby
    y[o + 13] = s * mbx + c * mby
    y[o + 14] = mz * sc[3]          # sc[3] = coupling factor (1 = full model)
    for k in range(3):
        y[o + 15 + k] = x[n + k] * sc[1]
    return y


@njit(cache=True)
def _integrate_load(y0, s, seg_id, present, kx, kb, kt, segf, n, last,
                    segr, wC, wR, wq, hint):
    """Fixed-step RK4 of the loaded model up to index `last`; returns all states."""
    m = y0.shape[0]
    Y = np.empty((last + 1, m))
    y = y0.copy()
    k1 = np.empty(m)
    k2 = np.empty(m)
    k3 = np.empty(m)
    k4 = np.empty(m)
    yt = np.empty(m)
    Y[0] = y
    hint[0] = 0
    for k in range(last):
        h = s[k + 1] - s[k]
        g = seg_id[k]
        _deriv_load_into(y, k1, n, g, present, kx, kb, kt, segf, segr, wC, wR, wq,
                         hint)
        for j in range(m):
            yt[j] = y[j] + 0.5 * h * k1[j]
        _deriv_load_into(yt, k2, n, g, present, kx, kb, kt, segf, segr, wC, wR, wq,
                         hint)
        for j in range(m):
            yt[j] = y[j] + 0.5 * h * k2[j]
        _deriv_load_into(yt, k3, n, g, present, kx, kb, kt, segf, segr, wC, wR, wq,
                         hint)
        for j in range(m):
            yt[j] = y[j] + h * k3[j]
        _deriv_load_into(yt, k4, n, g, present, kx, kb, kt, segf, segr, wC, wR, wq,
                         hint)
        for j in range(m):
            y[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        Y[k + 1] = y
    return Y


@njit(cache=True)
def _load_residual(x, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n, end_idx,
                   F, M, sc, segr, wC, wR, wq, hint):
    last = 0
    for i in range(n):
        if end_idx[i] > last:
            last = end_idx[i]
    y0 = _load_y0(x, alpha, beta, present[seg_id[0]], kt, n, sc)
    Y = _integrate_load(y0, s, seg_id, present, kx, kb, kt, segf, n, last,
                        segr, wC, wR, wq, hint)
    o = 2 * n
    res = np.empty(n + 5)
    yL = Y[last]
    # tip moment in the tip frame
    Mb = np.zeros(3)
    mb = np.zeros(3)
    for c in range(3):
        for r in range(3):
            Mb[c] += yL[o + 3 + 3 * r + c] * M[r]
            mb[c] += yL[o + 3 + 3 * r + c] * yL[o + 12 + r]
    for i in range(n):
        uz_end = Y[end_idx[i], n + i]
        if end_idx[i] == last and i == 0:
            uz_end -= Mb[2] / kt[0]
        res[i] = uz_end * sc[0]
    for k in range(3):
        res[n + k] = (yL[o + 15 + k] - F[k]) / sc[1]
    res[n + 3] = (mb[0] - Mb[0]) / sc[2]
    res[n + 4] = (mb[1] - Mb[1]) / sc[2]
    return res


@njit(cache=True)
def _load_jacobian(x, r, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n, end_idx,
                   F, M, sc, rel, segr, wC, wR, wq, hint):
    m = x.shape[0]
    J = np.empty((m, m))
    for j in range(m):
        hj = rel * (1.0 + abs(x[j]))
        xp = x.copy()
        xp[j] += hj
        rp = _load_residual(xp, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n,
                            end_idx, F, M, sc, segr, wC, wR, wq, hint)
        for i in range(m):
            J[i, j] = (rp[i] - r[i]) / hj
    return J


@njit(cache=True)
def _solve_load(x0, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n, end_idx, F, M,
                sc, tol, max_iter, segr, wC, wR, wq, hint, J0):
    """Damped quasi-Newton on the n + 5 scaled unknowns of the loaded model.

    J0: Jacobian to start from (e.g. the one of the previous, nearby pose), or an empty
    (0, 0) array.  A finite-difference Jacobian (n + 5 integrations) is built only when
    there is none or when the current one stops making progress; between rebuilds it is
    kept up to date with Broyden updates (no extra integrations).  The root and the
    tolerance are the same as with a full Newton step every iteration.
    Returns x, max |residual|, and the last Jacobian (for the next call)."""
    m = x0.shape[0]
    x = x0.copy()
    r = _load_residual(x, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n, end_idx,
                       F, M, sc, segr, wC, wR, wq, hint)
    rn = np.max(np.abs(r))
    if not np.isfinite(rn):
        return x, np.inf, np.empty((0, 0))
    fresh = J0.shape[0] != m
    if fresh:
        if rn < tol:
            return x, rn, np.empty((0, 0))
        J = _load_jacobian(x, r, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n,
                           end_idx, F, M, sc, 1e-7, segr, wC, wR, wq, hint)
    else:
        J = J0.copy()
    it = 0
    while it < max_iter and rn >= tol:
        if not np.all(np.isfinite(J)):
            break
        dx = np.linalg.lstsq(J, -r)[0]
        lam = 1.0
        improved = False
        # an old (Broyden) Jacobian gets few halvings: if they fail, rebuild it instead
        for _ls in range(12 if fresh else 3):
            xt = x + lam * dx
            rt = _load_residual(xt, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n,
                                end_idx, F, M, sc, segr, wC, wR, wq, hint)
            rtn = np.max(np.abs(rt))
            if rtn < rn:
                improved = True
                break
            lam *= 0.5
        if improved:
            # Broyden ("good") update along the step taken
            sx = xt - x
            ss = sx @ sx
            if ss > 0.0:
                Js = J @ sx
                for i in range(m):
                    c = (rt[i] - r[i] - Js[i]) / ss
                    for j in range(m):
                        J[i, j] += c * sx[j]
            slow = rtn > 0.5 * rn
            x, r, rn = xt, rt, rtn
            it += 1
            if slow and not fresh and rn >= tol:
                J = _load_jacobian(x, r, alpha, beta, s, seg_id, present, kx, kb, kt, segf,
                                   n, end_idx, F, M, sc, 1e-7, segr, wC, wR, wq, hint)
                fresh = True
            else:
                fresh = False
        elif fresh:
            break
        else:
            J = _load_jacobian(x, r, alpha, beta, s, seg_id, present, kx, kb, kt, segf, n,
                               end_idx, F, M, sc, 1e-7, segr, wC, wR, wq, hint)
            fresh = True
    return x, rn, J


@njit(cache=True)
def _wall_along(P, rts, wC, wR, wq):
    """Contact force per unit length (N,3) and penetration (N,) along a backbone."""
    N = P.shape[0]
    F = np.zeros((N, 3))
    pen = np.full(N, -1.0)
    hint = np.zeros(1, dtype=np.int64)
    for k in range(N):
        fx, fy, fz, pk = _wall_force(P[k, 0], P[k, 1], P[k, 2], rts[k, 0], rts[k, 1], wC, wR,
                                     wq, hint)
        F[k, 0] = fx
        F[k, 1] = fy
        F[k, 2] = fz
        pen[k] = pk
    return F, pen


class Wall:
    """Rigid channel wall for wall-guided insertion (contact with the robot body).

    C (M,3) centerline points and R (M,) radii (m), densely sampled (e.g.
    ctr_insert.Channel.C / .r).  The wall pushes every backbone point whose tube surface
    is outside the channel back toward the centerline with a stiff penalty force per unit
    length f = k * penetration (smoothed over `delta`), k = (sum EI of the tubes there) /
    l0^4.  l0 (`contact_len`) sets how rigid the wall is: smaller = stiffer wall, less
    penetration (~ curvature mismatch * l0^2), but a harder problem to solve.
    Frictionless.  Points behind the entrance / beyond the exit feel no wall (the force
    fades out over `edge`).
    """

    def __init__(self, C, R, contact_len: float = 10.0e-3, delta: float = 2.0e-5,
                 edge: float = 2.0e-3):
        self.C = np.ascontiguousarray(np.asarray(C, float).reshape(-1, 3))
        self.R = np.ascontiguousarray(np.asarray(R, float).ravel())
        if len(self.C) < 2 or len(self.R) != len(self.C):
            raise ValueError("Wall needs >= 2 centerline points and one radius per point.")
        self.contact_len = float(contact_len)
        self.delta = float(delta)
        self.edge = float(edge)

    def _unit(self, v):
        return v / max(float(np.linalg.norm(v)), 1e-30)

    def wq(self, scale: float = 1.0) -> np.ndarray:
        C = self.C
        return np.concatenate([[scale, self.delta], C[0],
                               self._unit(C[1] - C[0]), C[-1], self._unit(C[-1] - C[-2]),
                               [self.edge]])

    def copy(self) -> "Wall":
        return Wall(self.C, self.R, self.contact_len, self.delta, self.edge)


_NO_WALL = (np.zeros((2, 3)), np.ones(2), np.zeros(15))
_NO_JAC = np.empty((0, 0))     # _solve_load: no Jacobian to start from


@dataclass
class Loads:
    """External loads of the full Cosserat model, all in the robot base frame
    (z = insertion direction at the base plate)."""
    gravity: tuple = (0.0, 0.0, 0.0)     # m/s^2 (e.g. (0, 0, -9.81): robot pointing up)
    density: float = 6450.0              # kg/m^3 (Nitinol)
    tip_force: tuple = (0.0, 0.0, 0.0)   # N, at the distal end of tube 1
    tip_moment: tuple = (0.0, 0.0, 0.0)  # N m

    @property
    def active(self) -> bool:
        return bool(np.any(np.asarray(self.gravity, float) != 0) and self.density > 0
                    or np.any(np.asarray(self.tip_force, float) != 0)
                    or np.any(np.asarray(self.tip_moment, float) != 0))

    @property
    def z_symmetric(self) -> bool:
        """True if turning the whole robot about the base z axis turns the result with it
        (no load component across z)."""
        g = np.asarray(self.gravity, float) * (self.density > 0)
        f = np.asarray(self.tip_force, float)
        m = np.asarray(self.tip_moment, float)
        return bool(not np.any(g[:2]) and not np.any(f[:2]) and not np.any(m[:2]))

    def signature(self) -> list:
        return [round(float(v), 9) for v in (*self.gravity, self.density * (
            np.any(np.asarray(self.gravity, float) != 0)), *self.tip_force, *self.tip_moment)]


# ----------------------------------------------------------------------------
# Elastic stability
# ----------------------------------------------------------------------------
# Stability measure  S = det( d u_z(tube ends) / d u_z(base) ).
#   * S = 1 when the tubes do not interact (e.g. all straight).
#   * S > 0 on the stable solution branch.
#   * S -> 0 just before a snap (the stable branch ends in a fold, where the
#     shooting Jacobian becomes singular).
#   * S < 0 means the computed equilibrium is unstable (it would snap away).
# For two tubes this is exactly the classical condition J'(L) > 0 of the Jacobi
# equation, which reduces to lambda < pi/2 (no transmission) and to
# (Ls/L) * lambda * tan(lambda) < 1 with a straight transmission of length Ls.
STABILITY_WARN = 0.5   # below this the configuration is considered close to snapping


def stability_label(S: float) -> str:
    if not np.isfinite(S):
        return "unknown"
    if S < 0:
        return "UNSTABLE"
    if S < STABILITY_WARN:
        return "near snap"
    return "stable"


def pair_stability_report(tubes: list["Tube"]) -> list[dict]:
    """Design test for every tube pair (worst case: curved sections fully overlapping,
    relative rotation 180 deg).

    lambda = L_overlap * sqrt(c),  c = k_i k_j/(k_i+k_j) * kappa_i kappa_j * (1/GJ_i + 1/GJ_j)
    Ls     = (GJ_i * S_j + GJ_j * S_i) / (GJ_i + GJ_j)   (S = straight length of each tube)
    index  = (Ls / L) * lambda * tan(lambda)   (inf if lambda >= pi/2)
    The pair can never snap if index < 1.
    """
    out = []
    for i in range(len(tubes)):
        for j in range(i + 1, len(tubes)):
            a, b = tubes[i], tubes[j]
            L = min(a.curved_length, b.curved_length)
            if a.kappa <= 0 or b.kappa <= 0 or L <= 0:
                out.append({"pair": (i, j), "lambda": 0.0, "ls_over_l": 0.0, "index": 0.0,
                            "stable": True})
                continue
            c = (a.kb * b.kb / (a.kb + b.kb)) * a.kappa * b.kappa * (1 / a.kt + 1 / b.kt)
            lam = L * math.sqrt(c)
            Sa, Sb = a.length - a.curved_length, b.length - b.curved_length
            Ls = (a.kt * Sb + b.kt * Sa) / (a.kt + b.kt)
            idx = (Ls / L) * lam * math.tan(lam) if lam < math.pi / 2 else math.inf
            out.append({"pair": (i, j), "lambda": lam, "ls_over_l": Ls / L, "index": idx,
                        "stable": idx < 1.0})
    return out


def _rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------
@dataclass
class CTRState:
    q: np.ndarray
    s: np.ndarray               # (N,)    arc length
    p: np.ndarray               # (N,3)   backbone positions
    R: np.ndarray               # (N,3,3) backbone orientations
    psi: np.ndarray             # (N,n)   tube twist angles
    uz: np.ndarray              # (N,n)   tube torsional curvatures
    tube_end_idx: np.ndarray    # (n,)    index in s of each tube's distal end
    converged: bool
    residual: float
    info: dict = field(default_factory=dict)
    stability: float = float("nan")   # S = det(shooting Jacobian), see STABILITY_WARN

    @property
    def tip_pos(self) -> np.ndarray:
        return self.p[-1]

    @property
    def tip_R(self) -> np.ndarray:
        return self.R[-1]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class ConcentricTubeRobot:
    def __init__(self, tubes: list[Tube] | None = None, ds: float = 1.0e-3,
                 min_exposed: float = 1.0e-3, loads: Loads | None = None,
                 wall: Wall | None = None):
        """loads = None (or inactive loads): load-free model (fast).
        Otherwise the full Cosserat model with gravity and tip load (slower).
        wall: rigid channel wall (contact forces on the body, wall-guided insertion);
        it always uses the full Cosserat model."""
        self.tubes = tubes if tubes is not None else default_tubes()
        self.n = len(self.tubes)
        self.ds = ds
        self.min_exposed = min_exposed  # minimum length of outer tube beyond the base
        self.L = np.array([t.length for t in self.tubes])
        self.Lc = np.array([t.curved_length for t in self.tubes])
        self.kappa = np.array([t.kappa for t in self.tubes])
        self.kb = np.array([t.kb for t in self.tubes])
        self.kt = np.array([t.kt for t in self.tubes])
        self.area = np.array([math.pi * (t.od ** 2 - t.id ** 2) / 4.0 for t in self.tubes])
        if np.any(np.diff(self.L) > 0):
            raise ValueError("Tube lengths must decrease from inner to outer.")
        self._uz_guess = np.zeros(self.n)
        self._x_guess = None            # warm start of the loaded model
        self._J_last = _NO_JAC          # its shooting Jacobian (quasi-Newton start)
        self.loads = loads
        self.wall = wall
        self._hint = np.zeros(1, dtype=np.int64)   # nearest-wall-segment cache
        self._q_last = None                        # last converged pose (full model)
        # wall contact: give up after the warm start and the joint-path continuation
        # (no slow fallbacks); used by planners that try many trial poses
        self.fast_fail = False
        self.od = np.array([t.od for t in self.tubes])

    @property
    def loaded(self) -> bool:
        return self.loads is not None and self.loads.active

    @property
    def full(self) -> bool:
        """True if the full Cosserat model (internal force / moment) is used."""
        return self.loaded or self.wall is not None

    @property
    def model_name(self) -> str:
        name = "Cosserat with loads" if self.loaded else "Cosserat load-free"
        return name + (" + rigid wall contact" if self.wall is not None else "")

    def clone(self, warm: bool = False) -> "ConcentricTubeRobot":
        """Independent copy (same tubes, loads and wall), e.g. for a worker thread.
        warm=True also copies the warm-start state (last solution, and with a wall the
        last pose the contact path continues from), so the copy stays on the same
        solution branch."""
        ld = None if self.loads is None else Loads(**self.loads.__dict__)
        w = None if self.wall is None else self.wall.copy()
        c = ConcentricTubeRobot(self.tubes, self.ds, self.min_exposed, ld, w)
        if warm:
            c._uz_guess = self._uz_guess.copy()
            c._x_guess = None if self._x_guess is None else self._x_guess.copy()
            c._q_last = None if self._q_last is None else self._q_last.copy()
            c._J_last = self._J_last.copy()
        return c

    # ---------------- joint limits ----------------
    def project(self, q: np.ndarray) -> np.ndarray:
        """Project q onto the feasible set:
        beta_0 <= beta_1 <= ... <= beta_{n-1} <= 0
        d_0 >= d_1 >= ... >= d_{n-1} >= min_exposed
        """
        q = np.array(q, dtype=float).copy()
        n, L = self.n, self.L
        b = q[:n]
        b[n - 1] = np.clip(b[n - 1], self.min_exposed - L[n - 1], 0.0)
        for i in range(n - 2, -1, -1):
            lo = b[i + 1] + L[i + 1] - L[i]
            hi = b[i + 1]
            b[i] = np.clip(b[i], lo, hi)
        q[:n] = b
        return q

    def is_feasible(self, q: np.ndarray, tol: float = 1e-9) -> bool:
        return bool(np.allclose(self.project(q), q, atol=tol))

    # Box parameterisation of the feasible set (used by IK):
    #   x[n-1] = beta_{n-1} in [min_exposed - L_{n-1}, 0]
    #   x[i]   = t_i in [0,1],  beta_i = beta_{i+1} - t_i (L_i - L_{i+1})
    #   x[n:]  = alpha
    def x_bounds(self):
        n = self.n
        lo = np.full(2 * n, -np.inf)
        hi = np.full(2 * n, np.inf)
        lo[:n - 1], hi[:n - 1] = 0.0, 1.0
        lo[n - 1], hi[n - 1] = self.min_exposed - self.L[n - 1], 0.0
        return lo, hi

    def x_to_q(self, x: np.ndarray) -> np.ndarray:
        n, L = self.n, self.L
        q = np.empty(2 * n)
        q[n - 1] = x[n - 1]
        for i in range(n - 2, -1, -1):
            q[i] = q[i + 1] - x[i] * (L[i] - L[i + 1])
        q[n:] = x[n:]
        return q

    def q_to_x(self, q: np.ndarray) -> np.ndarray:
        q = self.project(q)
        n, L = self.n, self.L
        x = np.empty(2 * n)
        x[n - 1] = q[n - 1]
        for i in range(n - 1):
            span = L[i] - L[i + 1]
            x[i] = (q[i + 1] - q[i]) / span if span > 0 else 0.0
        x[n:] = q[n:]
        return x

    def home(self) -> np.ndarray:
        """Home configuration: every tube partially extended, all rotations zero."""
        n, L = self.n, self.L
        b = np.empty(n)
        b[n - 1] = -0.5 * L[n - 1]
        for i in range(n - 2, -1, -1):
            b[i] = b[i + 1] - 0.5 * (L[i] - L[i + 1])
        return self.project(np.concatenate([b, np.zeros(n)]))

    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.x_bounds()
        x = np.empty(2 * self.n)
        x[:self.n] = rng.uniform(lo[:self.n], hi[:self.n])
        x[self.n:] = rng.uniform(-np.pi, np.pi, self.n)
        return self.x_to_q(x)

    # ---------------- integration grid ----------------
    def _build_grid(self, beta: np.ndarray):
        d = beta + self.L
        c = np.maximum(d - self.Lc, 0.0)
        pts = np.unique(np.concatenate(([0.0], d, c)))
        pts = pts[(pts >= 0.0) & (pts <= d.max() + 1e-12)]
        s_parts, seg_ids, present, kx = [], [], [], []
        j = 0
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a < 1e-9:
                continue
            m = 0.5 * (a + b)
            pres = d > m
            present.append(pres.astype(np.int64))
            kx.append(np.where(pres & (m > c), self.kappa, 0.0))
            nst = max(2, int(math.ceil((b - a) / self.ds)))
            s_parts.append(np.linspace(a, b, nst + 1)[:-1])
            seg_ids.append(np.full(nst, j, dtype=np.int64))
            j += 1
        s = np.concatenate(s_parts + [np.array([pts[-1]])])
        return s, np.concatenate(seg_ids), np.array(present), np.array(kx), d

    # ---------------- forward kinematics ----------------
    def forward(self, q: np.ndarray, uz_guess: np.ndarray | None = None,
                with_stability: bool = False) -> CTRState:
        if self.full:
            return self._forward_loaded(q, uz_guess, with_stability)
        return self._forward_free(q, uz_guess, with_stability)

    def _forward_free(self, q: np.ndarray, uz_guess: np.ndarray | None = None,
                      with_stability: bool = False) -> CTRState:
        q = np.asarray(q, dtype=float)
        n = self.n
        beta, alpha = q[:n], q[n:] + ALPHA_OFFSET
        s, seg_id, present, kx, d = self._build_grid(beta)
        end_idx = np.array([int(np.argmin(np.abs(s - di))) for di in d])

        def shoot(uz0):
            psi0 = alpha - beta * uz0
            y0 = np.concatenate([psi0, uz0, np.zeros(3), _rotz(psi0[0]).ravel()])
            return _integrate(y0, s, seg_id, present, kx, self.kb, self.kt, n)

        def residual(uz0):
            Y = shoot(uz0)
            return np.array([Y[end_idx[i], n + i] for i in range(n)])

        # fast path: Newton shooting entirely in numba, warm-started
        best = None
        for g in (self._uz_guess if uz_guess is None else uz_guess, np.zeros(n)):
            x, r = _solve_shooting(np.asarray(g, float), alpha, beta, s, seg_id, present,
                                   kx, self.kb, self.kt, n, end_idx, 1e-11, 30)
            if best is None or r < best[1]:
                best = (x, float(r))
            if r < 1e-8:
                break
        if best[1] >= 1e-8:  # robust fallback (rarely needed)
            sol = root(residual, best[0], method="hybr", tol=1e-12)
            r = float(np.max(np.abs(residual(sol.x))))
            if r < best[1]:
                best = (sol.x, r)
        uz0, res = best
        if res >= 1e-8:
            # Near a snap the warm start lies on a branch that no longer exists;
            # try a few more starting points to find the solution after the snap.
            rng = np.random.default_rng(1)
            scale = max(1.0, float(np.max(self.kappa)))
            for _ in range(12):
                x, r = _solve_shooting(rng.normal(0.0, scale, n), alpha, beta, s, seg_id,
                                       present, kx, self.kb, self.kt, n, end_idx, 1e-11, 40)
                if r < res:
                    uz0, res = x, float(r)
                if r < 1e-8:
                    break
        converged = res < 1e-6

        S = float("nan")
        if with_stability and converged:
            args = (alpha, beta, s, seg_id, present, kx, self.kb, self.kt, n, end_idx)
            S = float(np.linalg.det(_shoot_jacobian(uz0, *args)))
            if S < 0:
                # Newton found an unstable equilibrium; a real robot would sit on a
                # stable one, so look for another solution with S > 0.
                rng = np.random.default_rng(0)
                scale = max(1.0, float(np.max(self.kappa)))
                for _ in range(12):
                    g = rng.normal(0.0, scale, n)
                    x, r = _solve_shooting(g, *args[:2], s, seg_id, present, kx,
                                           self.kb, self.kt, n, end_idx, 1e-11, 30)
                    if r < 1e-8:
                        S2 = float(np.linalg.det(_shoot_jacobian(x, *args)))
                        if S2 > 0:
                            uz0, res, S = x, float(r), S2
                            break
        if converged:
            self._uz_guess = uz0.copy()  # warm start for the next call

        Y = shoot(uz0)
        o = 2 * n
        return CTRState(
            q=q.copy(), s=s, p=Y[:, o:o + 3].copy(),
            R=Y[:, o + 3:o + 12].reshape(-1, 3, 3).copy(),
            psi=Y[:, :n].copy(), uz=Y[:, n:2 * n].copy(),
            tube_end_idx=end_idx, converged=converged, residual=res,
            info={"d": d, "uz0": uz0}, stability=S,
        )

    # ---------------- model with external loads ----------------
    def _load_scales(self) -> np.ndarray:
        Lsc = float(self.L.max())
        K = float(self.kb.sum())
        # curvature, force, moment scales; torsion-bending coupling factor
        return np.array([Lsc, K / Lsc ** 2, K / Lsc, 1.0])

    def _load_guess(self, st: CTRState, segf, seg_id, F, M, sc, lam=1.0) -> np.ndarray:
        """Unknowns from the static equilibrium of a known shape (the load-free one):
        nf(0) = F + int f ds,  m(0) = M + p_L x F + int p x f ds   (base frame)."""
        n = self.n
        p, s = st.p, st.s
        f = segf[np.append(seg_id, seg_id[-1])] * lam
        ds = np.diff(s)
        fm = 0.5 * (f[1:] + f[:-1]) * ds[:, None]
        pm = 0.5 * (p[1:] + p[:-1])
        n0 = lam * F + fm.sum(0)
        m0 = lam * M + np.cross(p[-1], lam * F) + np.cross(pm, fm).sum(0)
        mb = st.R[0].T @ m0
        x = np.empty(n + 5)
        x[:n] = st.info["uz0"] * sc[0]
        x[n:n + 3] = n0 / sc[1]
        x[n + 3:] = mb[:2] / sc[2]
        return x

    def _load_setup(self, q) -> dict:
        """Everything the full model needs at pose q that does not depend on the
        unknowns: integration grid, distributed loads, wall data."""
        q = np.asarray(q, dtype=float)
        n = self.n
        ld = self.loads if self.loaded else Loads()
        beta, alpha = q[:n], q[n:] + ALPHA_OFFSET
        s, seg_id, present, kx, d = self._build_grid(beta)
        end_idx = np.array([int(np.argmin(np.abs(s - di))) for di in d])
        gvec = np.asarray(ld.gravity, float) * ld.density
        segf = np.ascontiguousarray((present * self.area).sum(1)[:, None] * gvec[None, :])
        # wall: outer radius of the outermost tube in every grid segment
        wall = self.wall
        outer = np.array([np.max(np.nonzero(pr)[0]) if np.any(pr) else 0 for pr in present])
        l0 = wall.contact_len if wall is not None else 1.0
        segr = np.ascontiguousarray(np.column_stack(
            [self.od[outer] / 2.0, (present * self.kb).sum(1) / l0 ** 4]))
        wC, wR, wq_full = ((wall.C, wall.R, wall.wq()) if wall is not None else _NO_WALL)
        return {"q": q, "alpha": alpha, "beta": beta, "s": s, "seg_id": seg_id,
                "present": present, "kx": kx, "d": d, "end_idx": end_idx, "segf": segf,
                "F": np.asarray(ld.tip_force, float), "M": np.asarray(ld.tip_moment, float),
                "sc": self._load_scales(),
                "args": (alpha, beta, s, seg_id, present, kx, self.kb, self.kt, segf, n,
                         end_idx),
                "W": (segr, wC, wR, wq_full, self._hint)}

    def _loaded_state(self, c: dict, x, res: float, converged: bool,
                      S: float = float("nan")) -> CTRState:
        """Integrate the full model from the unknowns x and package the result."""
        n = self.n
        s, seg_id, present = c["s"], c["seg_id"], c["present"]
        y0 = _load_y0(x, c["alpha"], c["beta"], present[seg_id[0]], self.kt, n, c["sc"])
        Y = _integrate_load(y0, s, seg_id, present, c["kx"], self.kb, self.kt, c["segf"], n,
                            len(s) - 1, *c["W"])
        o = 2 * n
        extra = {}
        if self.wall is not None:
            segr, wC, wR, wq_full, _ = c["W"]
            rts = np.ascontiguousarray(segr[np.append(seg_id, seg_id[-1])])
            fw, pen = _wall_along(np.ascontiguousarray(Y[:, o:o + 3]), rts, wC, wR, wq_full)
            fm = np.linalg.norm(fw, axis=1)
            extra = {"wall_force": fw, "wall_pen": pen,
                     "contact_force": float(np.trapezoid(fm, s)),   # N, sum of |f| ds
                     "max_pen": float(pen.max())}
        return CTRState(
            q=c["q"].copy(), s=s, p=Y[:, o:o + 3].copy(),
            R=Y[:, o + 3:o + 12].reshape(-1, 3, 3).copy(),
            psi=Y[:, :n].copy(), uz=Y[:, n:2 * n].copy(),
            tube_end_idx=c["end_idx"], converged=converged, residual=res,
            info={"d": c["d"], "uz0": x[:n] / c["sc"][0], "x0": x,
                  "moment": Y[:, o + 12:o + 15].copy(), "force": Y[:, o + 15:o + 18].copy(),
                  **extra},
            stability=S,
        )

    def linearized_states(self, st: CTRState, Q) -> list[CTRState]:
        """First-order states at the poses Q (near st.q) from the converged full-model
        solution st, without solving: the unknowns follow the joints to first order,
        x(q) = x(q0) - J^-1 [r(x(q0), q) - r(x(q0), q0)]  (J = shooting Jacobian at q0).
        Costs one Jacobian (n + 5 integrations) plus two integrations per pose, instead
        of a full solve per pose, and has no solver noise: for finite-difference
        derivatives of anything computed from the state (e.g. the insertion planner).
        Path dependence (contact) is that of st.  Full model only."""
        if not self.full:
            raise ValueError("linearized_states needs the full model (loads or wall).")
        x = np.asarray(st.info["x0"], float)
        c0 = self._load_setup(st.q)
        r0 = _load_residual(x, *c0["args"], c0["F"], c0["M"], c0["sc"], *c0["W"])
        J = _load_jacobian(x, r0, *c0["args"], c0["F"], c0["M"], c0["sc"], 1e-7, *c0["W"])
        out = []
        for q in Q:
            c = self._load_setup(q)
            r = _load_residual(x, *c["args"], c["F"], c["M"], c["sc"], *c["W"])
            dx = np.linalg.lstsq(J, -(r - r0), rcond=None)[0]
            out.append(self._loaded_state(c, x + dx, st.residual, st.converged))
        return out

    def _forward_loaded(self, q, uz_guess=None, with_stability=False,
                        _inner=False) -> CTRState:
        n = self.n
        c = self._load_setup(q)
        q = c["q"]
        seg_id = c["seg_id"]
        segf, F, M, sc, args = c["segf"], c["F"], c["M"], c["sc"], c["args"]
        segr, wC, wR, wq_full, hint = c["W"]
        ok_tol = 1e-8
        wall = self.wall

        def wargs(lam=1.0):
            # continuation: the wall stiffness grows geometrically with lam (soft -> rigid)
            if wall is None or lam >= 1.0:
                return segr, wC, wR, wq_full, hint
            sc_w = 0.0 if lam <= 0.0 else 10.0 ** (-5.0 * (1.0 - lam))
            return segr, wC, wR, wall.wq(sc_w), hint

        jac = {"lam": None, "J": _NO_JAC}    # Jacobian of the last homotopy step

        def solve(x0, it=30, lam=1.0):
            # lam < 1: loads and torsion-bending coupling scaled by lam (homotopy from
            # the load-free model at lam = 0 to the full model at lam = 1)
            a = args[:8] + (segf * lam,) + args[9:]
            sc_ = sc.copy()
            sc_[3] = lam
            # start from the Jacobian of the last solve of the full problem (a nearby
            # pose), or of the previous homotopy step
            J0 = self._J_last if lam >= 1.0 else (
                jac["J"] if jac["lam"] is not None and 0 < lam - jac["lam"] <= 0.5
                else _NO_JAC)
            x, r, J = _solve_load(np.asarray(x0, float), *a, F * lam, M * lam, sc_, 1e-10,
                                  it, *wargs(lam), J0)
            r = float(r)
            if J.shape[0] and r < ok_tol:
                if lam >= 1.0:
                    self._J_last = J
                jac["lam"], jac["J"] = lam, J
            return x, r

        def continue_from(free):
            """Continuation from a load-free solution (exact at lam = 0), so the
            result stays on the same equilibrium branch."""
            xb, rb = None, np.inf
            for steps in ((4, 12) if wall is None else (10, 30)):
                xk = self._load_guess(free, segf, seg_id, F, M, sc, 0.0)
                for k in range(1, steps + 1):
                    xk, r = solve(xk, 40, k / steps)
                    if r >= ok_tol:
                        break
                if r < rb:
                    xb, rb = xk, r
                if rb < ok_tol:
                    break
            return xb, rb

        # warm starts with wall contact: a solve that has not converged after 12
        # quasi-Newton steps rarely does (97 % converge within 12); following the joint
        # motion in smaller steps (below) is cheaper, and is how the robot really moves
        it_warm = 12 if wall is not None else 30
        x, res = None, np.inf
        if uz_guess is None and self._x_guess is not None:
            x, res = solve(self._x_guess, it_warm)      # warm start
        if (res >= ok_tol and wall is not None and not _inner and uz_guess is None
                and self._q_last is not None):
            # Rigid wall: the robot gets here by moving from the last solved pose, so
            # follow that motion in smaller joint steps (quasi-static insertion), each
            # warm-started from the previous one.
            q_last = self._q_last.copy()
            dq = q - q_last
            dq[n:] = (dq[n:] + np.pi) % (2 * np.pi) - np.pi
            saved = (self._x_guess.copy(), q_last.copy(), self._uz_guess.copy())
            for nsub in ((2, 4, 8) if self.fast_fail else (2, 4, 8, 16)):
                good = True
                for j in range(1, nsub):
                    stj = self._forward_loaded(q_last + dq * (j / nsub), _inner=True)
                    if not stj.converged:
                        good = False
                        break
                if good:
                    xt, r = solve(self._x_guess, it_warm)
                    if r < res:
                        x, res = xt, r
                    if res < ok_tol:
                        break
                self._x_guess, self._q_last, self._uz_guess = (saved[0].copy(),
                                                               saved[1].copy(),
                                                               saved[2].copy())
        quick = wall is not None and x is not None and (_inner or self.fast_fail)
        if res >= ok_tol and not quick:
            free = self._forward_free(q, uz_guess)
            x, res = continue_from(free)
            if res >= ok_tol:                           # direct start, full loads
                xt, r = solve(self._load_guess(free, segf, seg_id, F, M, sc), 40)
                if r < res:
                    x, res = xt, r
        if res >= ok_tol and not quick:
            # near a snap: other starting torsions
            rng = np.random.default_rng(1)
            scale = max(1.0, float(np.max(self.kappa))) * sc[0]
            base = x.copy()
            for _ in range(12):
                x0 = base.copy()
                x0[:n] = rng.normal(0.0, scale, n)
                xt, r = solve(x0, 40)
                if r < res:
                    x, res = xt, r
                if r < ok_tol:
                    break
        converged = res < 1e-6

        S = float("nan")
        if with_stability and converged:
            S = self._load_stability(x, args, F, M, sc, wargs())
            if S < 0:
                # an unstable equilibrium: take the stable branch the load-free model
                # chooses and carry it over to the loads
                free = self._forward_free(q, uz_guess, with_stability=True)
                if free.converged and free.stability > 0:
                    xt, r = continue_from(free)
                    if r < ok_tol:
                        S2 = self._load_stability(xt, args, F, M, sc, wargs())
                        if S2 > 0:
                            x, res, S = xt, r, S2
            if S < 0:
                # otherwise look for a stable one from other starting torsions
                rng = np.random.default_rng(0)
                scale = max(1.0, float(np.max(self.kappa))) * sc[0]
                for _ in range(12):
                    x0 = x.copy()
                    x0[:n] = rng.normal(0.0, scale, n)
                    xt, r = solve(x0)
                    if r < ok_tol:
                        S2 = self._load_stability(xt, args, F, M, sc, wargs())
                        if S2 > 0:
                            x, res, S = xt, r, S2
                            break
        if converged:
            self._x_guess = x.copy()                    # warm start for the next call
            self._uz_guess = x[:n] / sc[0]
            self._q_last = q.copy()

        return self._loaded_state(c, x, res, converged, S)

    def _load_stability(self, x, args, F, M, sc, W) -> float:
        """S of the loaded model = det of the full shooting Jacobian
        d(tip / tube-end conditions) / d(base unknowns). Dimensionless (the scaling
        cancels), equal to the load-free S when the loads go to zero."""
        r = _load_residual(x, *args, F, M, sc, *W)
        J = _load_jacobian(x, r, *args, F, M, sc, 1e-6, *W)
        return float(np.linalg.det(J))

    def tip(self, q: np.ndarray) -> np.ndarray:
        return self.forward(q).tip_pos
