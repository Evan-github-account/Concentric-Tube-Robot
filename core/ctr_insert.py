"""
Concentric Tube Robot - insertion into a confined space
=======================================================

Channel
-------
A user-defined confined space: a centerline through waypoints (x, y, z) with a
radius r at every waypoint (linear between waypoints).  The free space is the
union of balls of radius r(u) along the (optionally smoothed) centerline, u = arc
length along it.  Points behind the entrance plane (first waypoint, normal = start
tangent) or beyond the exit plane are outside the channel and are not constrained.

    clearance(point) = r(u*) - |point - c(u*)| - OD(s)/2
    u* = nearest centerline point, OD(s) = outer diameter of the outermost tube
    present at backbone arc length s.  clearance < 0 = the tube wall cuts the
    channel wall (contact / collision).

Follow-the-leader (FTL) deviation
---------------------------------
During an insertion the body should stay on the curve the tip has already swept.
Reference curve = backbone at the start of the insertion + the tip positions
reached so far.  FTL deviation of a pose = largest distance of its backbone from
that reference curve (0 = perfect follow-the-leader).

Insertion planner
-----------------
The tip follows the channel centerline from the retracted pose to a given depth
in small steps.  Each step is a bounded least-squares problem on the full
Cosserat model (joint limits exact, warm start = previous step):

    r = [ tip - c(u_k)                                   (mm)
          w_wall   * max(0, margin - clearance_j)       (mm, every backbone point j)
          w_center * dist(point_j, centerline) / sqrt(M) (mm, shape: keep centred)
          w_ftl    * dist(point_j, reference)  / sqrt(M) (mm, shape: follow the leader)
          stability penalty (optional),  reg * (x - x_prev) ]

A step that fails is split in half (up to `depth` times), as in track_step.
Contact forces are not modelled: with margin <= 0 the wall may be touched, but the
model then still predicts the free shape.

Units: SI (m) inside, mm in the channel files and in reports.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from core.ctr_model import ConcentricTubeRobot, CTRState, Wall

MM = 1e3


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def _catmull_rom(P: np.ndarray, R: np.ndarray, step: float):
    """Centripetal Catmull-Rom spline through P (no loops or overshoot, also for unevenly
    spaced waypoints), resampled about every `step`; the radius R is interpolated
    linearly along each segment."""
    if len(P) < 3:
        return _resample_polyline(P, R, step)
    Pe = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out_p, out_r = [], []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = Pe[i], Pe[i + 1], Pe[i + 2], Pe[i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-12) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-12) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-12) ** 0.5
        n = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / step)))
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out_p.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        u = (t[:, 0] - t1) / (t2 - t1)
        out_r.append(R[i] + (R[i + 1] - R[i]) * u)
    out_p.append(P[-1:])
    out_r.append(R[-1:])
    return np.vstack(out_p), np.concatenate(out_r)


def _resample_polyline(P: np.ndarray, R: np.ndarray, step: float):
    """Linear polyline resampled about every `step` (keeps the waypoints)."""
    out_p, out_r = [], []
    for i in range(len(P) - 1):
        n = max(1, int(math.ceil(np.linalg.norm(P[i + 1] - P[i]) / step)))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out_p.append(P[i] + (P[i + 1] - P[i]) * t)
        out_r.append(R[i] + (R[i + 1] - R[i]) * t[:, 0])
    out_p.append(P[-1:])
    out_r.append(R[-1:])
    return np.vstack(out_p), np.concatenate(out_r)


def nearest_on_polyline(X: np.ndarray, C: np.ndarray):
    """For points X (K,3) and polyline C (M,3): (distance (K,), segment index (K,),
    segment parameter t in [0,1] (K,)).  Brute force, vectorised."""
    X = np.atleast_2d(X)
    if len(C) == 1:
        d = np.linalg.norm(X - C[0], axis=1)
        return d, np.zeros(len(X), int), np.zeros(len(X))
    A, B = C[:-1], C[1:]
    AB = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-30)
    AX = X[:, None, :] - A[None, :, :]                       # (K, M-1, 3)
    t = np.clip(np.einsum("kmj,mj->km", AX, AB) / L2, 0.0, 1.0)
    D = AX - t[:, :, None] * AB[None]
    d2 = np.einsum("kmj,kmj->km", D, D)
    j = np.argmin(d2, axis=1)
    k = np.arange(len(X))
    return np.sqrt(d2[k, j]), j, t[k, j]


# ----------------------------------------------------------------------------
# Channel
# ----------------------------------------------------------------------------
class Channel:
    """Confined space = tube of radius r(u) around a centerline (see module doc).

    waypoints : (N,4) rows x, y, z, r in metres (N >= 2)
    smooth    : Catmull-Rom spline through the waypoints (else straight segments)
    """

    def __init__(self, waypoints, smooth: bool = True, name: str = "Custom",
                 step: float = 1.0e-3):
        W = np.asarray(waypoints, float).reshape(-1, 4)
        if len(W) < 2:
            raise ValueError("A channel needs at least 2 waypoints.")
        if np.any(W[:, 3] <= 0):
            raise ValueError("Every channel radius must be > 0.")
        keep = np.r_[True, np.linalg.norm(np.diff(W[:, :3], axis=0), axis=1) > 1e-9]
        W = W[keep]
        if len(W) < 2:
            raise ValueError("The waypoints must not all coincide.")
        self.waypoints = W
        self.smooth = bool(smooth)
        self.name = name
        f = _catmull_rom if smooth else _resample_polyline
        self.C, self.r = f(W[:, :3], W[:, 3], step)
        seg = np.linalg.norm(np.diff(self.C, axis=0), axis=1)
        self.u = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.u[-1])
        self.t_in = self._unit(self.C[1] - self.C[0])
        self.t_out = self._unit(self.C[-1] - self.C[-2])

    @staticmethod
    def _unit(v):
        return v / max(np.linalg.norm(v), 1e-30)

    # ---------------- (de)serialisation, mm ----------------
    def to_dict(self) -> dict:
        return {"name": self.name, "smooth": self.smooth,
                "waypoints_mm": (self.waypoints * MM).round(6).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Channel":
        return cls(np.asarray(d["waypoints_mm"], float) / MM, d.get("smooth", True),
                   d.get("name", "Custom"))

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Channel":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    # ---------------- queries ----------------
    def point_at(self, u) -> np.ndarray:
        u = np.clip(np.atleast_1d(np.asarray(u, float)), 0.0, self.length)
        return np.stack([np.interp(u, self.u, self.C[:, k]) for k in range(3)], axis=1)

    def query(self, X: np.ndarray):
        """For points X (K,3): (distance to centerline, local radius, arc length u of the
        nearest centerline point, inside flag = between the entrance and exit planes)."""
        X = np.atleast_2d(X)
        d, j, t = nearest_on_polyline(X, self.C)
        r = self.r[j] + t * (self.r[j + 1] - self.r[j]) if len(self.C) > 1 else self.r[j]
        u = self.u[j] + t * (self.u[j + 1] - self.u[j]) if len(self.C) > 1 else self.u[j]
        inside = (((X - self.C[0]) @ self.t_in) >= 0.0) & (((X - self.C[-1]) @ self.t_out) <= 0.0)
        return d, r, u, inside

    def wall_lines(self, n_rings: int = 40, n_seg: int = 24, n_long: int = 6) -> np.ndarray:
        """Wireframe of the channel wall as one polyline with NaN breaks (m)."""
        uu = np.linspace(0.0, self.length, max(2, n_rings))
        P = self.point_at(uu)
        R = np.interp(uu, self.u, self.r)
        # tangent and a smoothly transported normal frame
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-30)
        a = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        N = [self._unit(np.cross(T[0], a))]
        for k in range(1, len(T)):
            n = N[-1] - (N[-1] @ T[k]) * T[k]
            N.append(self._unit(n) if np.linalg.norm(n) > 1e-9
                     else self._unit(np.cross(T[k], a)))
        N = np.array(N)
        Bv = np.cross(T, N)
        nan = np.full((1, 3), np.nan)
        out = []
        ang = np.linspace(0, 2 * np.pi, n_seg + 1)
        for k in range(len(P)):
            ring = P[k] + R[k] * (np.cos(ang)[:, None] * N[k] + np.sin(ang)[:, None] * Bv[k])
            out += [ring, nan]
        for a_ in np.linspace(0, 2 * np.pi, n_long, endpoint=False):
            out += [P + R[:, None] * (math.cos(a_) * N + math.sin(a_) * Bv), nan]
        return np.vstack(out)


def preset_channel(name: str, radius_mm: float = 5.0) -> Channel:
    """Example channels (mm in the comments); the entrance is at the base plate."""
    r = radius_mm

    def arc(p0, t0, bend_dir, R, ang_deg, n=None):
        """Points of an arc from p0 with tangent t0 bending toward bend_dir (a waypoint
        about every 12 deg: few points to edit, the spline follows the arc closely)."""
        n = max(2, int(round(ang_deg / 12.0))) if n is None else n
        t0 = np.asarray(t0, float) / np.linalg.norm(t0)
        b = np.asarray(bend_dir, float)
        b = b - (b @ t0) * t0
        b /= np.linalg.norm(b)
        th = np.radians(np.linspace(0, ang_deg, n + 1))[1:]
        pts = p0 + R * np.sin(th)[:, None] * t0 + R * (1 - np.cos(th))[:, None] * b
        t_end = math.cos(th[-1]) * t0 + math.sin(th[-1]) * b
        return pts, t_end

    z = np.array([0.0, 0.0, 1.0])
    if name == DEMO_PRESET:
        # Spatial 4-arc channel: the bending plane turns 60 deg about the channel axis at
        # every arc (a helix-like 3D curve), radii 170 / 130 / 120 / 110 mm, total turning
        # 105 deg, 243 mm long, channel radius 12 mm.  Verified with the tubes in
        # data/tubes.json: full insertion with the default planner settings (80 steps,
        # contact-free: every pose and move OK).
        r = DEMO_RADIUS_MM
        P = [np.zeros(3), np.array([0, 0, 5.0])]
        t, b = z.copy(), np.array([1.0, 0.0, 0.0])
        for R_, ang, phi in ((170.0, 20.0, 0.0), (130.0, 30.0, 60.0), (120.0, 30.0, 60.0),
                             (110.0, 25.0, 60.0)):
            ph = math.radians(phi)                     # turn the bending plane about t
            b = b * math.cos(ph) + np.cross(t, b) * math.sin(ph)
            pts, t_new = arc(P[-1], t, b, R_, ang)
            a_ = math.radians(ang)
            b = -math.sin(a_) * t + math.cos(a_) * b   # bending direction at the arc end
            t = t_new
            P = np.vstack([P, pts])
    elif name == "Straight":
        P = np.array([[0, 0, 0], [0, 0, 90], [0, 0, 180.0]])
    elif name == "Single bend":
        P = [np.zeros(3), np.array([0, 0, 5.0])]
        a, _ = arc(P[-1], z, [1, 0, 0], 160.0, 60.0)
        P = np.vstack([P, a])
    elif name == "S-curve":
        P = [np.zeros(3), np.array([0, 0, 5.0])]
        a1, t1 = arc(P[-1], z, [1, 0, 0], 150.0, 30.0)
        a2, _ = arc(a1[-1], t1, [-1, 0, 0], 130.0, 40.0)
        P = np.vstack([P, a1, a2])
    elif name == "3D bend":
        P = [np.zeros(3), np.array([0, 0, 5.0])]
        a1, t1 = arc(P[-1], z, [1, 0, 0], 160.0, 35.0)
        a2, _ = arc(a1[-1], t1, [0, 1, 0], 120.0, 40.0)
        P = np.vstack([P, a1, a2])
    else:
        raise ValueError(f"Unknown preset {name!r}")
    P = np.asarray(P, float)
    W = np.column_stack([P, np.full(len(P), r)]) / MM
    return Channel(W, smooth=True, name=name)


DEMO_PRESET = "Demo 3D (verified)"
DEMO_RADIUS_MM = 12.0
PRESETS = (DEMO_PRESET, "Single bend", "S-curve", "3D bend", "Straight")


# ----------------------------------------------------------------------------
# Clearance of a robot pose
# ----------------------------------------------------------------------------
def outer_radius_along(model: ConcentricTubeRobot, st: CTRState, s: np.ndarray) -> np.ndarray:
    """Outer radius of the outermost tube present at arc lengths s."""
    d = st.info["d"]
    od = np.array([t.od for t in model.tubes])
    out = np.full(len(s), od[0] / 2)
    for i in range(model.n):                       # inner to outer: outer ones overwrite
        out = np.where(s <= d[i] + 1e-12, od[i] / 2, out)
    return out


def resample_backbone(st: CTRState, m: int):
    """m points evenly spaced in arc length from the base to the tip: (P, s)."""
    s = np.linspace(st.s[0], st.s[-1], m)
    P = np.stack([np.interp(s, st.s, st.p[:, k]) for k in range(3)], axis=1)
    return P, s


@dataclass
class Clearance:
    s: np.ndarray          # arc length of the checked points (m)
    p: np.ndarray          # points (m)
    clear: np.ndarray      # clearance (m), +inf outside the channel
    center_dist: np.ndarray
    inside: np.ndarray

    @property
    def min(self) -> float:
        return float(np.min(self.clear)) if np.any(self.inside) else float("inf")

    @property
    def n_contact(self) -> int:
        return int(np.sum(self.clear < 0))


def clearance(model: ConcentricTubeRobot, st: CTRState, ch: Channel,
              m: int | None = None) -> Clearance:
    """Clearance of the backbone (all model points, or m resampled points)."""
    if m is None:
        P, s = st.p, st.s
    else:
        P, s = resample_backbone(st, m)
    d, r, _, inside = ch.query(P)
    c = r - d - outer_radius_along(model, st, s)
    c = np.where(inside, c, np.inf)
    return Clearance(s=s, p=P, clear=c, center_dist=np.where(inside, d, 0.0), inside=inside)


def contact_patches(st: CTRState, min_force: float = 1e-6) -> list[dict]:
    """Wall-guided model: the contact regions of a pose.  Each run of touching backbone
    points is one patch with
      s0, s1 : arc length where it starts / ends (m),  s : force-weighted centre (m)
      pos    : force-weighted centre point (m),  F : resultant force on the robot (N, 3)
      mag    : |F| (N),  fmax : largest force per unit length in the patch (N/m)."""
    f = st.info.get("wall_force")
    pen = st.info.get("wall_pen")
    if f is None or pen is None:
        return []
    s, P = st.s, st.p
    on = pen > 0
    N = len(s)
    out = []
    k = 0
    while k < N:
        if not on[k]:
            k += 1
            continue
        j = k
        while j + 1 < N and on[j + 1]:
            j += 1
        lo, hi = max(k - 1, 0), min(j + 1, N - 1)     # the force is ~0 at the neighbours
        ss, ff, pp = s[lo:hi + 1], f[lo:hi + 1], P[lo:hi + 1]
        mag = np.linalg.norm(ff, axis=1)
        if len(ss) > 1:
            F = np.trapezoid(ff, ss, axis=0)
            w = float(np.trapezoid(mag, ss))
        else:
            F, w = np.zeros(3), 0.0
        if w > 0:
            pos = np.trapezoid(pp * mag[:, None], ss, axis=0) / w
            sc = float(np.trapezoid(ss * mag, ss) / w)
        else:
            pos, sc = P[k].copy(), float(s[k])
        if np.linalg.norm(F) >= min_force:
            out.append({"s0": float(s[k]), "s1": float(s[j]), "s": sc, "pos": pos, "F": F,
                        "mag": float(np.linalg.norm(F)), "fmax": float(mag.max())})
        k = j + 1
    return out


# ----------------------------------------------------------------------------
# Follow-the-leader
# ----------------------------------------------------------------------------
def ftl_deviation(st: CTRState, reference: np.ndarray, m: int = 120) -> float:
    """Largest distance (m) of the backbone from the reference curve."""
    P, _ = resample_backbone(st, m)
    d, _, _ = nearest_on_polyline(P, reference)
    return float(d.max())


def retracted(model: ConcentricTubeRobot, alpha=None) -> np.ndarray:
    """All tubes pulled back: every tube end at the base plate (+ min_exposed)."""
    n = model.n
    q = np.concatenate([model.min_exposed - model.L,
                        np.zeros(n) if alpha is None else np.asarray(alpha, float)])
    return model.project(q)


DEPLOY_STRATEGIES = ("Outer first (telescoping)", "All together (proportional)",
                     "Inner first (reverse)")


def deployment_schedule(model: ConcentricTubeRobot, strategy: str, ext: np.ndarray,
                        alpha, n_steps: int = 120) -> np.ndarray:
    """Joint sequence (n_steps+1, 2n) from the retracted pose to the pose in which
    tube i sticks out ext[i] beyond tube i+1 (ext[n-1]: outer tube beyond the base).
    All strategies end in the same pose; only the order of the motions differs."""
    n = model.n
    ext = np.maximum(np.asarray(ext, float), 0.0)
    m0 = model.min_exposed
    d_end = m0 + np.cumsum(ext[::-1])[::-1]          # tube end positions at the end
    d_end = np.minimum(d_end, model.L)
    d0 = np.full(n, m0)
    out = []
    lam = np.linspace(0.0, 1.0, n_steps + 1)
    if strategy.startswith("All"):
        for l in lam:
            out.append(d0 + l * (d_end - d0))
    else:
        order = range(n - 1, -1, -1) if strategy.startswith("Outer") else range(n)
        # phase k: tube k (and every tube inside it, carried along) extends
        lengths = np.array([d_end[i] - (d_end[i + 1] if i + 1 < n else m0) for i in range(n)])
        total = max(lengths.sum(), 1e-12)
        d = d0.copy()
        out.append(d.copy())
        for i in order:
            k = max(1, int(round(n_steps * lengths[i] / total)))
            start = d.copy()
            for l in np.linspace(0.0, 1.0, k + 1)[1:]:
                d = start.copy()
                if strategy.startswith("Outer"):
                    # tube i and all inner tubes move together
                    d[:i + 1] = start[:i + 1] + l * lengths[i]
                else:
                    # inner first: tube i extends to its final end; outer tubes follow later
                    d[i] = start[i] + l * (d_end[i] - start[i])
                    # keep the inner tubes ahead of tube i (joint limits)
                    d[:i] = np.maximum(d[:i], d[i])
                out.append(d.copy())
            d = out[-1].copy()
    Q = []
    a = np.asarray(alpha, float)
    for d in out:
        Q.append(model.project(np.concatenate([d - model.L, a])))
    return np.array(Q)


def ftl_profile(model: ConcentricTubeRobot, Q: np.ndarray, ch: Channel | None = None):
    """Run the joint sequence Q; returns dict of arrays per step: depth (tip arc
    length), ftl deviation, tip path, min clearance (if a channel is given), S."""
    st0 = model.forward(Q[0], with_stability=True)
    ref = [st0.p.copy()]
    tips = [st0.tip_pos.copy()]
    dev, depth, clr, S = [0.0], [st0.s[-1]], [], [st0.stability]
    if ch is not None:
        clr.append(clearance(model, st0, ch, 120).min)
    for q in Q[1:]:
        st = model.forward(q, with_stability=True)
        tips.append(st.tip_pos.copy())
        refc = np.vstack([ref[0], np.array(tips)])
        dev.append(ftl_deviation(st, refc))
        depth.append(st.s[-1])
        S.append(st.stability)
        if ch is not None:
            clr.append(clearance(model, st, ch, 120).min)
    return {"depth": np.array(depth), "dev": np.array(dev), "tips": np.array(tips),
            "clear": np.array(clr) if clr else None, "S": np.array(S)}


# ----------------------------------------------------------------------------
# Insertion planner
# ----------------------------------------------------------------------------
@dataclass
class InsertStep:
    q: np.ndarray
    state: CTRState
    target: np.ndarray        # tip target on the centerline (m)
    tip_error: float          # m
    min_clear: float          # m (inf: no point inside the channel)
    n_contact: int            # backbone points with clearance < 0
    ftl_dev: float            # m
    success: bool
    nfev: int = 0
    info: dict = field(default_factory=dict)


@dataclass
class InsertOptions:
    margin: float = 0.5e-3        # wanted clearance (m); <= 0 allows touching
    w_tip: float = 5.0            # weight of the tip target
    w_wall: float = 20.0          # weight of the wall penalty
    w_center: float = 0.3         # weight of keeping the body on the centerline
    w_ftl: float = 0.5            # weight of follow-the-leader
    tip_tol: float = 0.5e-3       # tip error accepted (m)
    min_stability: float | None = None
    stab_weight: float = 200.0
    reg: float = 1e-2             # pull toward the previous pose
    n_body: int = 60              # backbone points in the residual
    depth: int = 3                # step splitting
    restarts: int = 4             # extra starts (other rotations) if a step fails
    stall: float = 3e-3           # a step that misses its target by more is a stall (m)
    backtracks: int = 3           # on a stall: go back and try other rotations
    backtrack_len: int = 5        # targets to go back
    max_nfev: int = 150
    # ---- wall-guided insertion (rigid wall, contact allowed) ----
    contact: bool = False         # True: the wall may guide the robot (contact model)
    contact_len: float = 10e-3    # wall model length l0 (smaller = stiffer wall)
    max_force: float | None = None  # limit of the total contact force (N), None = off
    w_force: float = 10.0         # weight of the force limit (per N)
    pen_limit: float = 3e-3       # largest model penetration accepted (m)
    w_lateral: float = 0.3        # contact mode: weight of the tip's distance from the
                                  # centerline (the tip only has to advance to the depth)


class InsertionPlanner:
    def __init__(self, model: ConcentricTubeRobot, channel: Channel,
                 opt: InsertOptions | None = None):
        self.opt = opt or InsertOptions()
        if self.opt.contact:
            # wall-guided: the model itself feels the channel wall
            model = model.clone()
            model.wall = Wall(channel.C, channel.r, contact_len=self.opt.contact_len)
            model.fast_fail = True      # trial poses: no slow fallbacks
            # every model solve is ~10-100x slower with contact: a lighter search
            o = self.opt
            o.restarts = min(o.restarts, 2)
            o.depth = min(o.depth, 2)
            o.backtracks = min(o.backtracks, 1)
            o.max_nfev = min(o.max_nfev, 80)
        self.model = model
        self.ch = channel
        self._last = None          # (x, state) of the last residual evaluation
        self.lo, self.hi = model.x_bounds()
        n = model.n
        self.xscale = np.concatenate([model.L[:-1] - model.L[1:], [1.0], np.full(n, 0.02)])

    # residual of one step
    def _residual(self, x, target, reference, x_ref, w_reg):
        m, o = self.model, self.opt
        use_stab = o.min_stability is not None
        st = m.forward(m.x_to_q(x), with_stability=use_stab)
        self._last = (np.array(x, float), st)
        return self._residual_of(st, x, target, reference, x_ref, w_reg)

    def _jacobian(self, x, target, reference, x_ref, w_reg):
        """Jacobian of _residual for the full model (loads / wall contact): forward
        differences on first-order states (ConcentricTubeRobot.linearized_states) instead
        of a full model solve per joint: cheaper, and free of solver noise."""
        x = np.array(x, float)
        if self._last is None or not np.array_equal(self._last[0], x):
            self._residual(x, target, reference, x_ref, w_reg)
        st = self._last[1]
        r0 = self._residual_of(st, x, target, reference, x_ref, w_reg)
        if not st.converged:
            return self._fd_jacobian(x, r0, target, reference, x_ref, w_reg)
        m = self.model
        X, H = [], []
        for j in range(len(x)):
            h = 1e-7 * max(1.0, abs(x[j]))
            if x[j] + h > self.hi[j]:          # stay inside the bounds
                h = -h
            xj = x.copy()
            xj[j] += h
            X.append(xj)
            H.append(h)
        states = m.linearized_states(st, [m.x_to_q(xj) for xj in X])
        J = np.empty((len(r0), len(x)))
        for j, (xj, sj) in enumerate(zip(X, states)):
            J[:, j] = (self._residual_of(sj, xj, target, reference, x_ref, w_reg) - r0) / H[j]
        return J

    def _fd_jacobian(self, x, r0, target, reference, x_ref, w_reg):
        """Plain forward differences with full model solves (fallback)."""
        J = np.empty((len(r0), len(x)))
        for j in range(len(x)):
            h = 1e-7 * max(1.0, abs(x[j]))
            if x[j] + h > self.hi[j]:
                h = -h
            xj = x.copy()
            xj[j] += h
            J[:, j] = (self._residual(xj, target, reference, x_ref, w_reg) - r0) / h
        return J

    def _residual_of(self, st, x, target, reference, x_ref, w_reg):
        """The residual of one planner step for the model state st at x."""
        m, o = self.model, self.opt
        use_stab = o.min_stability is not None
        if o.contact:
            # the tip has to reach the depth along the channel; being pushed off the
            # centerline by the wall is allowed (weak preference for the centre)
            r = [[o.w_tip * self._tip_progress_error(st.tip_pos, target) * MM]]
            dt, _, _, _ = self.ch.query(st.tip_pos[None])
            r.append([o.w_lateral * dt[0] * MM])
        else:
            r = [o.w_tip * (st.tip_pos - target) * MM]
        P, s = resample_backbone(st, o.n_body)
        d, rad, _, inside = self.ch.query(P)
        c = rad - d - outer_radius_along(m, st, s)
        # contact-free: keep the margin;  wall-guided: only limit the model penetration
        allow = -o.pen_limit if o.contact else o.margin
        viol = np.where(inside, np.maximum(0.0, allow - c), 0.0)
        r.append(o.w_wall * viol * MM)
        if o.contact:
            r.append([0.0 if st.converged else 1e3])
            if o.max_force is not None:
                Fc = st.info.get("contact_force", 0.0)
                r.append([o.w_force * max(0.0, Fc - o.max_force)])
        w = 1.0 / math.sqrt(o.n_body)
        if o.w_center > 0:
            r.append(o.w_center * w * np.where(inside, d, 0.0) * MM)
        if o.w_ftl > 0 and reference is not None:
            # the leader is the current tip: reference = swept curve up to it
            dr, _, _ = nearest_on_polyline(P, np.vstack([reference, st.tip_pos]))
            r.append(o.w_ftl * w * dr * MM)
        if use_stab:
            S = st.stability if np.isfinite(st.stability) else -1.0
            r.append([o.stab_weight * max(0.0, o.min_stability - S)])
        if w_reg > 0:
            r.append(w_reg * (x - x_ref) * self.xscale * MM)
        # a failed model solve can leave NaN / inf: make it a large finite residual
        return np.nan_to_num(np.concatenate(r), nan=1e4, posinf=1e4, neginf=-1e4)

    def _tip_progress_error(self, tip, target) -> float:
        """Arc length along the channel from the target to the tip (contact mode)."""
        _, _, ut, _ = self.ch.query(np.vstack([tip, target]))
        return float(ut[0] - ut[1])

    def _violation(self, st: CTRState, cl: Clearance) -> float:
        """How much a pose breaks the rules (0 = fine): wall contact (contact-free mode),
        or penetration / contact force over the limits (wall-guided mode)."""
        o = self.opt
        if not st.converged:
            return 1e3
        if not o.contact:
            return 10.0 * cl.n_contact
        v = 10.0 * max(0.0, -cl.min - o.pen_limit) * MM
        if o.max_force is not None:
            v += 10.0 * max(0.0, st.info.get("contact_force", 0.0) - o.max_force)
        return v

    def evaluate(self, q, target, reference) -> InsertStep:
        st = self.model.forward(q, with_stability=True)
        cl = clearance(self.model, st, self.ch)
        dev = (ftl_deviation(st, np.vstack([reference, st.tip_pos]))
               if reference is not None else 0.0)
        o = self.opt
        if o.contact:
            err = abs(self._tip_progress_error(st.tip_pos, target))
        else:
            err = float(np.linalg.norm(st.tip_pos - target))
        stab_ok = (o.min_stability is None or o.contact
                   or (np.isfinite(st.stability) and st.stability >= o.min_stability - 1e-3))
        viol = self._violation(st, cl)
        ok = st.converged and err < o.tip_tol and viol == 0.0 and stab_ok
        info = {"viol": viol}
        if o.contact:
            info["contact_force"] = st.info.get("contact_force", 0.0)
            info["max_pen"] = st.info.get("max_pen", 0.0)
            info["lateral"] = float(self.ch.query(st.tip_pos[None])[0][0])
        return InsertStep(q=np.asarray(q, float).copy(), state=st, target=np.asarray(target),
                          tip_error=err, min_clear=cl.min, n_contact=cl.n_contact,
                          ftl_dev=dev, success=ok, info=info)

    def motion_check(self, q_a, q_b, m: int = 120):
        """The poses between q_a and q_b on the straight joint-space line the motors
        follow (end points excluded; about every 2 mm / 5 deg), solved in order from q_a
        (wall-guided: quasi-static motion).  Returns (smallest clearance, largest
        violation, largest contact force)."""
        n = self.model.n
        dq = np.abs(np.asarray(q_b, float) - np.asarray(q_a, float))
        k = int(min(20, math.ceil(max(dq[:n].max() / 2e-3, dq[n:].max() / math.radians(5)))))
        worst, viol, fmax = float("inf"), 0.0, 0.0
        if self.opt.contact:
            self.model.forward(q_a)                  # start the motion from q_a
        for lam in np.linspace(0.0, 1.0, k + 1)[1:-1]:
            q = (1.0 - lam) * np.asarray(q_a, float) + lam * np.asarray(q_b, float)
            st = self.model.forward(q)
            cl = clearance(self.model, st, self.ch, m)
            worst = min(worst, cl.min)
            viol = max(viol, self._violation(st, cl))
            fmax = max(fmax, st.info.get("contact_force", 0.0))
        if self.opt.contact:
            self.model.forward(q_b)                  # leave the model at q_b
        return worst, viol, fmax

    def motion_clearance(self, q_a, q_b, m: int = 120) -> float:
        return self.motion_check(q_a, q_b, m)[0]

    def _solve(self, target, q_start, reference, q_ref) -> InsertStep:
        m, o = self.model, self.opt
        eps = 1e-9
        if o.contact:
            m.forward(q_ref)        # contact states depend on the path: start at q_ref
        x0 = np.clip(m.q_to_x(q_start), self.lo + eps, self.hi - eps)
        x_ref = np.clip(m.q_to_x(q_ref), self.lo + eps, self.hi - eps)
        # full model (loads / wall) without the stability constraint: derivatives from
        # first-order states, no model solve per joint (S is not linearized)
        jac = (self._jacobian if o.contact and o.min_stability is None else "2-point")
        self._last = None
        sol = least_squares(self._residual, x0, jac=jac,
                            args=(target, reference, x_ref, o.reg),
                            bounds=(self.lo, self.hi), method="trf", diff_step=1e-7,
                            xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=o.max_nfev)
        res = self.evaluate(m.x_to_q(sol.x), target, reference)
        res.nfev = sol.nfev
        # the move from the previous pose must not break the rules either
        mc, mv, mf = self.motion_check(q_ref, res.q)
        res.info["move_clear"] = mc
        res.info["move_force"] = mf
        res.info["move_viol"] = mv
        if mv > 0:
            res.success = False
        return res

    def step(self, target_a, target_b, q_prev, reference, depth=None,
             q_start=None) -> list[InsertStep]:
        """Solve target_b starting from q_prev (or q_start; the motion always starts at
        q_prev).  If that fails, split the step in half.  Returns the chain of poses
        (one, or more after splitting); the last one is at target_b."""
        depth = self.opt.depth if depth is None else depth
        res = self._solve(target_b, q_prev if q_start is None else q_start, reference,
                          q_prev)
        if res.success or depth == 0:
            return [res]
        mid = 0.5 * (target_a + target_b)
        c1 = self.step(target_a, mid, q_prev, reference, depth - 1, q_start)
        if not c1[-1].success:
            return [res] if res.tip_error <= c1[-1].tip_error else c1
        c2 = self.step(mid, target_b, c1[-1].q, reference, depth - 1)
        if c2[-1].success or c2[-1].tip_error < res.tip_error:
            return c1 + c2
        return [res]

    @staticmethod
    def _score(chain: list[InsertStep]) -> float:
        r = chain[-1]
        return ((0.0 if r.success else 1e3) + r.tip_error * MM + r.info.get("viol", 0.0)
                + r.info.get("move_viol", 0.0))

    def robust_step(self, target_a, target_b, q_prev, reference, rng) -> list[InsertStep]:
        """step(); if it fails, (1) relax the shape preferences (follow-the-leader, then
        centring: the wall and the tip target are what must hold), (2) start the solver
        from other tube rotations (same translations; the regularisation still pulls
        toward q_prev)."""
        o = self.opt
        best = self.step(target_a, target_b, q_prev, reference)
        w0 = (o.w_ftl, o.w_center)
        try:
            tried = {w0}
            for wf, wc in ((0.0, w0[1]), (0.0, 0.3 * w0[1]), (0.3 * w0[0], 0.0)):
                if best[-1].success:
                    break
                if (wf, wc) in tried:
                    continue
                tried.add((wf, wc))
                o.w_ftl, o.w_center = wf, wc
                c = self.step(target_a, target_b, q_prev, reference)
                if self._score(c) < self._score(best):
                    best = c
        finally:
            o.w_ftl, o.w_center = w0
        n = self.model.n
        for k in range(o.restarts):
            if best[-1].success:
                break
            q0 = np.asarray(q_prev, float).copy()
            q0[n:] += rng.normal(0.0, 0.4 + 0.2 * k, n)
            c = self.step(target_a, target_b, q_prev, reference, depth=1, q_start=q0)
            if self._score(c) < self._score(best):
                best = c
        return best

    def targets(self, q_start: np.ndarray, depth_m: float, n_steps: int) -> np.ndarray:
        """Tip targets: from the start tip to the channel entrance (if apart), then
        along the centerline to arc length depth_m."""
        tip0 = self.model.forward(q_start).tip_pos
        _, _, u0, _ = self.ch.query(tip0[None])
        u0 = float(u0[0])
        u1 = float(np.clip(depth_m, u0, self.ch.length))
        T = self.ch.point_at(np.linspace(u0, u1, max(2, n_steps + 1)))
        return T[1:]

    def run(self, q_start: np.ndarray, depth_m: float, n_steps: int,
            stop=None, on_step=None) -> list[InsertStep]:
        """Plan the whole insertion; returns every pose to visit (split steps add
        intermediate poses).

        on_step(k, n_targets, poses): after every target, with the current list of
        planned poses (it can get shorter after a backtrack).
        stop: threading.Event (or anything with is_set()) to cancel.
        When a step misses its target by more than opt.stall, the planner goes back
        opt.backtrack_len targets and tries other tube rotations from there (up to
        opt.backtracks times).  If that does not help it stops; the last pose then has
        info['stalled'] = True: the tubes cannot follow the channel any further."""
        o = self.opt
        targets = self.targets(q_start, depth_m, n_steps)
        st0 = self.model.forward(q_start, with_stability=True)
        base_ref = st0.p.copy()
        q_start = np.asarray(q_start, float)
        tip_start = st0.tip_pos.copy()
        chains: list[list[InsertStep]] = []        # one chain per target
        rng = np.random.default_rng(0)
        backtracks, best_poses, best_k = 0, [], -1
        perturb_at = None
        k = 0
        n = self.model.n
        while k < len(targets):
            if stop is not None and stop.is_set():
                break
            poses = [r for c in chains for r in c]
            q = poses[-1].q if poses else q_start
            prev_t = targets[k - 1] if k > 0 else tip_start
            tips = [tip_start] + [r.state.tip_pos for r in poses]
            ref = np.vstack([base_ref, np.array(tips)])
            if perturb_at == k:
                # after a backtrack: start this step from other rotations
                q0 = q.copy()
                q0[n:] += rng.normal(0.0, 1.0, n)
                chain = self.step(prev_t, targets[k], q, ref, q_start=q0)
                if not chain[-1].success:
                    alt = self.robust_step(prev_t, targets[k], q, ref, rng)
                    if self._score(alt) < self._score(chain):
                        chain = alt
                perturb_at = None
            else:
                chain = self.robust_step(prev_t, targets[k], q, ref, rng)
            chains.append(chain)
            poses = poses + chain
            if on_step is not None:
                on_step(k, len(targets), list(poses))
            res = chain[-1]
            if not res.success and res.tip_error > o.stall:
                if k > best_k:
                    best_k, best_poses = k, list(poses)
                if backtracks < o.backtracks and k > 0:
                    backtracks += 1
                    k = max(0, k - o.backtrack_len)
                    chains = chains[:k]
                    perturb_at = k
                    continue
                # give up: return the attempt that got deepest, without the failed poses
                # at its end (they cannot be executed)
                while len(best_poses) > 1 and not best_poses[-1].success:
                    best_poses.pop()
                best_poses[-1].info["stalled"] = True
                if on_step is not None:
                    on_step(k, len(targets), list(best_poses))
                return best_poses
            k += 1
        return [r for c in chains for r in c]
