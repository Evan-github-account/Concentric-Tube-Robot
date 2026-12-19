"""
Neural-network forward kinematics and inverse kinematics for the CTR
=====================================================================

1. Data      : samples generated with the Cosserat model (ctr_model.py).
2. Neural FK : MLP  (translations, relative rotations) -> tip position, tip
               direction and stability measure S.
               Symmetry is built in: rotating all tubes by the same angle rotates
               the robot rigidly about z, so the network only sees the relative
               rotations alpha2-alpha1, alpha3-alpha1 and its output is rotated
               back by alpha1 analytically. With gravity / tip loads across the
               base z axis this symmetry does not hold, so the network then also
               sees alpha1 and predicts in the base frame (NeuralFK.sym = False).
3. Neural IK : batched Levenberg-Marquardt on the network (many starting points
               at once), joint limits enforced through the box parameterisation x.
               Optionally refined with the physical model.

Notes
-----
* Labels are computed by continuation from the aligned configuration (see
  label_by_continuation) so that every joint vector has one consistent label,
  even where the model has several equilibria.
* Samples with S < STABILITY_WARN can be excluded (near-snap region).
* Data generation runs on all CPU cores (core/ctr_datagen.py).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from core import ctr_datagen
from core.ctr_datagen import label_by_continuation  # noqa: F401 (re-export)
from core.ctr_model import ConcentricTubeRobot
from core.ctr_ik import IKResult, inverse_kinematics, direction_error

torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
MM = 1e3


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@dataclass
class Dataset:
    """Training samples. dir and S may contain NaN where they are unknown
    (e.g. measured data: only joints and tip position are available)."""
    x: np.ndarray      # (N,6) box parameters (see ConcentricTubeRobot.x_to_q)
    pos: np.ndarray    # (N,3) tip position (mm)
    dir: np.ndarray    # (N,3) tip direction (unit), NaN = unknown
    S: np.ndarray      # (N,)  stability measure, NaN = unknown

    def __len__(self):
        return len(self.x)

    @property
    def has_dir(self) -> bool:
        return bool(np.isfinite(self.dir).all(1).any())

    @property
    def has_S(self) -> bool:
        return bool(np.isfinite(self.S).any())

    def describe(self) -> str:
        nd = int(np.isfinite(self.dir).all(1).sum())
        ns = int(np.isfinite(self.S).sum())
        if nd == len(self) and ns == len(self):
            return f"{len(self)} samples"
        return f"{len(self)} samples (direction: {nd}, S: {ns})"


def concat_datasets(a: Dataset, b: Dataset) -> Dataset:
    return Dataset(np.vstack([a.x, b.x]), np.vstack([a.pos, b.pos]),
                   np.vstack([a.dir, b.dir]), np.concatenate([a.S, b.S]))


# CSV columns: joints as shown in the Forward tab (mm, deg), tip in the robot base frame
CSV_COLUMNS = ["beta1_mm", "beta2_mm", "beta3_mm", "alpha1_deg", "alpha2_deg", "alpha3_deg",
               "x_mm", "y_mm", "z_mm", "dx", "dy", "dz", "S"]
_REQUIRED = CSV_COLUMNS[:9]


def save_csv(path: str, model: ConcentricTubeRobot, ds: Dataset):
    """Write the dataset as CSV (unknown values are left empty)."""
    Q = np.array([model.x_to_q(x) for x in ds.x])
    A = np.column_stack([Q[:, :3] * MM, np.degrees(Q[:, 3:]), ds.pos, ds.dir, ds.S])
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(CSV_COLUMNS) + "\n")
        for row in A:
            f.write(",".join("" if not np.isfinite(v) else f"{v:.9g}" for v in row) + "\n")


def load_csv(path: str, model: ConcentricTubeRobot):
    """Read measured / exported samples. Returns (Dataset, info dict).

    Required columns (header names, any order): beta1_mm beta2_mm beta3_mm
    alpha1_deg alpha2_deg alpha3_deg x_mm y_mm z_mm.  Optional: dx dy dz S.
    tube 1 = inner tube.  Comma, semicolon or tab separated; empty / missing
    values are treated as unknown.  Joint vectors outside the joint limits are
    projected onto the limits (counted in info['clamped'])."""
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("The file is empty.")
    sep = max([",", ";", "\t"], key=lines[0].count)
    head = [h.strip().lower() for h in lines[0].split(sep)]
    missing = [c for c in _REQUIRED if c not in head]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing) +
                         "\nExpected header: " + ",".join(CSV_COLUMNS))
    col = {c: head.index(c.lower()) for c in CSV_COLUMNS if c.lower() in head}
    rows, bad = [], 0
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(sep)]
        vals = []
        for c in CSV_COLUMNS:
            k = col.get(c)
            try:
                vals.append(float(parts[k]) if k is not None and k < len(parts) and parts[k]
                            else np.nan)
            except ValueError:
                vals.append(np.nan)
        if not np.all(np.isfinite(vals[:9])):
            bad += 1
            continue
        rows.append(vals)
    if not rows:
        raise ValueError("No valid rows (joints and x y z must all be numbers).")
    A = np.array(rows)
    q = np.column_stack([A[:, :3] / MM, np.radians(A[:, 3:6])])
    qp = np.array([model.project(qi) for qi in q])
    clamped = int(np.sum(np.any(np.abs(qp[:, :3] - q[:, :3]) > 1e-7, axis=1)))
    X = np.array([model.q_to_x(qi) for qi in qp])
    D = A[:, 9:12].copy()
    n = np.linalg.norm(D, axis=1, keepdims=True)
    ok = np.isfinite(n[:, 0]) & (n[:, 0] > 1e-9)
    D[ok] /= n[ok]
    D[~ok] = np.nan
    ds = Dataset(X, A[:, 6:9], D, A[:, 12])
    return ds, {"rows": len(rows), "skipped": bad, "clamped": clamped}


def generate_dataset(model: ConcentricTubeRobot, n: int, exclude_snap: bool = True,
                     seed: int = 0, progress=None, stop=None,
                     workers: int | None = None) -> Dataset:
    """Sample random joints within the limits and label them with the Cosserat model,
    in parallel on `workers` processes (None / 0 = all cores but one, 1 = serial).
    The samples depend only on the seed, not on the number of workers.
    progress(done, n) is called periodically; stop() -> True aborts."""
    X, P, D, S = ctr_datagen.generate(model, n, exclude_snap=exclude_snap, seed=seed,
                                      workers=workers, progress=progress, stop=stop)
    return Dataset(X, P, D, S)


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
def _rotz_apply(v, c, s):
    """Rotate (...,3) vectors about z by the angle with cos c, sin s."""
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1],
                        v[..., 2]], dim=-1)


def model_symmetric(model: ConcentricTubeRobot) -> bool:
    """True if turning all tubes by the same angle turns the result about z (no load
    across the base z axis). Gravity across z breaks this symmetry."""
    return not model.loaded or model.loads.z_symmetric


ACTIVATIONS = {"SiLU": nn.SiLU, "Tanh": nn.Tanh, "GELU": nn.GELU, "Softplus": nn.Softplus}


class NeuralFK(nn.Module):
    N_OUT = 7   # [pos_c(3), dir_c(3), S]

    def __init__(self, model: ConcentricTubeRobot, hidden: int = 256, layers: int = 3,
                 sym: bool | None = None, activation: str = "SiLU"):
        """sym = True: rigid-rotation symmetry built in (outputs in the frame rotated by
        -alpha1, only relative rotations as inputs). sym = False (loads across z):
        absolute alpha1 is an input as well and the outputs are in the base frame."""
        super().__init__()
        self.hidden, self.layers = hidden, layers
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation {activation!r}")
        self.activation = activation
        self.sym = model_symmetric(model) if sym is None else bool(sym)
        self.N_IN = 7 if self.sym else 9
        self.has_dir = self.has_S = True   # which outputs were trained
        lo, hi = model.x_bounds()
        self.register_buffer("b_lo", torch.tensor(float(lo[model.n - 1])))
        self.register_buffer("b_hi", torch.tensor(float(hi[model.n - 1])))
        self.register_buffer("y_mean", torch.zeros(self.N_OUT))
        self.register_buffer("y_std", torch.ones(self.N_OUT))
        mods, d = [], self.N_IN
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), ACTIVATIONS[activation]()]   # smooth -> smooth Jacobian
            d = hidden
        mods.append(nn.Linear(d, self.N_OUT))
        self.net = nn.Sequential(*mods)

    # ---- features / outputs ----
    def features(self, x):
        t = x[..., 0:2] * 2 - 1
        b = ((x[..., 2:3] - self.b_lo) / (self.b_hi - self.b_lo)) * 2 - 1
        rel = x[..., 4:6] - x[..., 3:4]
        f = [t, b, torch.sin(rel), torch.cos(rel)]
        if not self.sym:
            f += [torch.sin(x[..., 3:4]), torch.cos(x[..., 3:4])]
        return torch.cat(f, dim=-1)

    def forward_canonical(self, x):
        """Standardised network output in the frame rotated by -alpha1."""
        return self.net(self.features(x))

    def forward(self, x):
        """x (...,6) -> pos (mm), dir (unit), S   in the base frame."""
        y = self.forward_canonical(x) * self.y_std + self.y_mean
        if self.sym:
            c, s = torch.cos(x[..., 3]), torch.sin(x[..., 3])
        else:
            c, s = torch.ones_like(x[..., 3]), torch.zeros_like(x[..., 3])
        pos = _rotz_apply(y[..., 0:3], c, s)
        d = y[..., 3:6]
        d = _rotz_apply(d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9), c, s)
        return pos, d, y[..., 6]

    # ---- training targets ----
    def canonical_targets(self, ds: Dataset) -> np.ndarray:
        a1 = ds.x[:, 3] if self.sym else np.zeros(len(ds.x))
        c, s = np.cos(-a1), np.sin(-a1)

        def rot(v):
            return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)

        S = np.clip(ds.S, -2.0, 15.0)[:, None]
        return np.hstack([rot(ds.pos), rot(ds.dir), S])


@dataclass
class TrainReport:
    epochs: int
    train_loss: list
    val_loss: list
    pos_rmse_mm: float
    pos_max_mm: float
    dir_rmse_deg: float
    S_rmse: float
    seconds: float
    has_dir: bool = True    # False: direction was not in the data (network output unusable)
    has_S: bool = True      # False: stability was not in the data
    pos_p50_mm: float = float("nan")   # median position error (robust to a few outliers)
    pos_p90_mm: float = float("nan")
    best_epoch: int = 0     # epoch whose weights were kept (keep_best)
    lr_hist: list = None    # learning rate per epoch


SCHEDULERS = ("cosine", "plateau", "onecycle")
LOSSES = ("mse", "huber")


def train(net: NeuralFK, ds: Dataset, epochs: int = 300, batch: int = 512,
          lr: float = 2e-3, val_frac: float = 0.1, seed: int = 0,
          progress=None, stop=None, lr_final_ratio: float = 0.01,
          weights: tuple = (1.0, 0.5, 0.2), weight_decay: float = 0.0,
          scheduler: str = "cosine", plateau_patience: int = 10, plateau_factor: float = 0.5,
          early_stop: int = 0, loss: str = "mse", huber_delta: float = 0.1,
          keep_best: bool = False) -> TrainReport:
    """Train with Adam (AdamW if weight_decay > 0).

    scheduler: 'cosine'   lr -> lr * lr_final_ratio along a cosine,
               'plateau'  automatic: lr *= plateau_factor whenever the validation loss
                          has not improved for plateau_patience epochs (floor lr * lr_final_ratio),
               'onecycle' warm-up to lr, then anneal to lr * lr_final_ratio.
    early_stop > 0: stop after that many epochs without a validation improvement.
    loss: 'mse' or 'huber' (residuals beyond huber_delta, in standardised units, count
          linearly, so a few discontinuous / near-snap labels pull the fit less).
    keep_best: restore the weights with the lowest validation loss at the end.
    The loss curves are always reported as weighted MSE so runs are comparable.
    weights = loss weights of (position, direction, stability). progress(epoch, train, val)."""
    if scheduler not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler {scheduler!r}")
    if loss not in LOSSES:
        raise ValueError(f"Unknown loss {loss!r}")
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    X = torch.tensor(ds.x, dtype=torch.float32)
    Y = torch.tensor(net.canonical_targets(ds), dtype=torch.float32)
    n = len(X)
    perm = torch.randperm(n, generator=g)
    n_val = max(1, int(val_frac * n))
    iv, it = perm[:n_val], perm[n_val:]
    # unknown targets (NaN) are masked out of the loss
    Mk = torch.isfinite(Y)
    Yt, Mt = Y[it], Mk[it]
    cnt = Mt.sum(0)
    mean = torch.where(Mt, Yt, 0.0).sum(0) / cnt.clamp_min(1)
    var = (torch.where(Mt, Yt - mean, 0.0) ** 2).sum(0) / (cnt - 1).clamp_min(1)
    mean = torch.where(cnt > 0, mean, 0.0)
    std = torch.where(cnt > 1, var.sqrt(), 1.0).clamp_min(1e-6)
    net.y_mean.copy_(mean)
    net.y_std.copy_(std)
    Yn = torch.where(Mk, (Y - net.y_mean) / net.y_std, 0.0)
    M = Mk.float()
    wp, wd, ws = (float(v) for v in weights)
    w = torch.tensor([wp, wp, wp, wd, wd, wd, ws])   # pos, dir, S weights

    net.has_dir = bool(Mk[it, 3:6].all(1).any())
    net.has_S = bool(Mk[it, 6].any())

    def errs(b):
        """(squared error, element loss) per element, both weighted and masked."""
        r = net.forward_canonical(X[b]) - Yn[b]
        sq = r ** 2
        if loss == "huber":
            a = r.abs()
            el = torch.where(a < huber_delta, 0.5 * sq / huber_delta, a - 0.5 * huber_delta)
        else:
            el = sq
        k = M[b].sum().clamp_min(1)
        return (sq * w * M[b]).sum() / k, (el * w * M[b]).sum() / k

    if weight_decay > 0:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=lr)
    lr_min = lr * lr_final_ratio
    steps_per_ep = math.ceil(len(it) / batch)
    if scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_min)
    elif scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=plateau_factor, patience=plateau_patience,
            threshold=1e-3, min_lr=lr_min)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15,
            # starts at lr/25, ends at (lr/25)/final_div_factor = lr * lr_final_ratio
            final_div_factor=max(1.0, 1.0 / (25.0 * lr_final_ratio)) if lr_final_ratio > 0
            else 1e4)
    tr_hist, va_hist, lr_hist = [], [], []
    best, best_ep, best_state, since_best = math.inf, 0, None, 0
    net.train()
    for ep in range(epochs):
        idx = it[torch.randperm(len(it), generator=g)]
        tot = 0.0
        lr_hist.append(opt.param_groups[0]["lr"])
        for k in range(0, len(idx), batch):
            b = idx[k:k + batch]
            mse, lo = errs(b)
            opt.zero_grad()
            lo.backward()
            opt.step()
            if scheduler == "onecycle":
                sched.step()
            tot += mse.item() * len(b)
        with torch.no_grad():
            vl = errs(iv)[0].item()
        if scheduler == "cosine":
            sched.step()
        elif scheduler == "plateau":
            sched.step(vl)
        tr_hist.append(tot / len(idx))
        va_hist.append(vl)
        if vl < best * (1 - 1e-4):
            best, best_ep, since_best = vl, ep + 1, 0
            if keep_best:
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            since_best += 1
        if progress is not None:
            progress(ep + 1, tr_hist[-1], vl)
        if stop is not None and stop():
            break
        if early_stop > 0 and since_best >= early_stop:
            break
    if keep_best and best_state is not None:
        net.load_state_dict(best_state)
    else:
        best_ep = len(tr_hist)
    net.eval()

    # metrics on the validation split, in physical units
    with torch.no_grad():
        pos, d, S = net(X[iv])
    P_true = torch.tensor(ds.pos[iv.numpy()], dtype=torch.float32)
    D_true = torch.tensor(ds.dir[iv.numpy()], dtype=torch.float32)
    e = (pos - P_true).norm(dim=1)
    ang = torch.rad2deg(torch.acos((d * D_true).sum(1).clamp(-1, 1)))   # NaN if unknown
    S_true = torch.tensor(np.clip(ds.S[iv.numpy()], -2, 15), dtype=torch.float32)

    def rms(v):
        v = v[torch.isfinite(v)]
        return float(torch.sqrt((v ** 2).mean())) if len(v) else float("nan")

    en = e.numpy()
    return TrainReport(len(tr_hist), tr_hist, va_hist,
                       rms(e), float(e.max()), rms(ang), rms(S - S_true),
                       time.perf_counter() - t0, net.has_dir, net.has_S,
                       float(np.percentile(en, 50)), float(np.percentile(en, 90)),
                       best_ep, lr_hist)


# ----------------------------------------------------------------------------
# Inference helpers
# ----------------------------------------------------------------------------
class NeuralRobot:
    """Wraps a trained NeuralFK for numpy use (float64 copy for accurate IK)."""

    def __init__(self, model: ConcentricTubeRobot, net: NeuralFK):
        self.model = model
        self.net = net.eval()
        self.net64 = NeuralFK(model, net.hidden, net.layers, net.sym,
                              net.activation).double()
        self.net64.load_state_dict({k: v.double() for k, v in net.state_dict().items()})
        self.net64.eval()
        self.has_dir, self.has_S = net.has_dir, net.has_S
        lo, hi = model.x_bounds()
        self.lo = torch.tensor(np.where(np.isfinite(lo), lo, -1e9), dtype=torch.float64)
        self.hi = torch.tensor(np.where(np.isfinite(hi), hi, 1e9), dtype=torch.float64)
        self.scale = torch.tensor(np.concatenate(
            [model.L[:-1] - model.L[1:], [1.0], np.full(model.n, 0.02)]) * MM,
            dtype=torch.float64)

    # ---- FK ----
    @torch.no_grad()
    def fk_q(self, Q: np.ndarray):
        """Q (N,6) or (6,) joint vectors -> pos (mm), dir, S as numpy."""
        Q = np.atleast_2d(Q)
        X = torch.tensor(np.array([self.model.q_to_x(q) for q in Q]), dtype=torch.float64)
        p, d, S = self.net64(X)
        return p.numpy(), d.numpy(), S.numpy()

    # ---- IK ----
    @torch.no_grad()
    def ik(self, target: np.ndarray, q0: np.ndarray, target_dir: np.ndarray | None = None,
           min_stability: float | None = None, n_starts: int = 48, iters: int = 40,
           reg: float = 1e-3, ang_weight: float = 50.0, seed: int = 0):
        """Batched Levenberg-Marquardt on the network.
        target in metres (like ctr_ik). Returns (q, predicted pos error mm, info)."""
        t0 = time.perf_counter()
        model = self.model
        rng = np.random.default_rng(seed)
        x0 = model.q_to_x(model.project(q0))
        starts = [x0]
        for _ in range(n_starts - 1):
            starts.append(model.q_to_x(model.random_q(rng)))
        X = torch.tensor(np.array(starts), dtype=torch.float64)
        x_ref = torch.tensor(x0, dtype=torch.float64)
        tgt = torch.tensor(np.asarray(target) * MM, dtype=torch.float64)
        # outputs the network was not trained on are ignored here (the physics
        # refinement in neural_ik still enforces them)
        if not self.has_dir:
            target_dir = None
        if not self.has_S:
            min_stability = None
        dt = None if target_dir is None else torch.tensor(
            np.asarray(target_dir) / np.linalg.norm(target_dir), dtype=torch.float64)

        def residual(Xb):
            p, d, S = self.net64(Xb)
            r = [p - tgt]
            if dt is not None:
                r.append((d - dt) * ang_weight)
            if min_stability is not None:
                r.append((200.0 * torch.relu(min_stability - S))[..., None])
            if reg > 0:
                r.append(reg * (Xb - x_ref) * self.scale)
            return torch.cat(r, dim=-1)

        B, m = X.shape
        lam = torch.full((B,), 1e-3, dtype=torch.float64)
        r = residual(X)
        cost = (r ** 2).sum(1)
        h = 1e-6
        eye = torch.eye(m, dtype=torch.float64)
        for _ in range(iters):
            Xp = (X[:, None, :] + h * eye[None]).reshape(-1, m)       # forward differences
            J = ((residual(Xp).reshape(B, m, -1) - r[:, None, :]) / h).transpose(1, 2)
            JtJ = J.transpose(1, 2) @ J
            g = (J.transpose(1, 2) @ r[..., None])[..., 0]
            A = JtJ + lam[:, None, None] * (torch.diag_embed(torch.diagonal(JtJ, dim1=1, dim2=2))
                                            + 1e-6 * eye)
            step = -torch.linalg.solve(A, g)
            Xn = torch.minimum(torch.maximum(X + step, self.lo), self.hi)
            rn = residual(Xn)
            cn = (rn ** 2).sum(1)
            better = cn < cost
            X = torch.where(better[:, None], Xn, X)
            r = torch.where(better[:, None], rn, r)
            cost = torch.where(better, cn, cost)
            lam = torch.where(better, lam * 0.3, lam * 10.0).clamp(1e-9, 1e9)

        # choose: task error first, then closeness to q0 (continuity)
        p, d, S = self.net64(X)
        task = (p - tgt).norm(dim=1)
        if dt is not None:
            task = task + ang_weight * torch.acos((d * dt).sum(1).clamp(-1, 1))
        if min_stability is not None:
            task = task + 200.0 * torch.relu(min_stability - S)
        dist = ((X - x_ref) * self.scale).norm(dim=1)
        score = task + 1e-3 * dist
        ok = task < task.min() + 0.05
        score = torch.where(ok, dist, score + 1e9)
        k = int(torch.argmin(score))
        q = model.x_to_q(X[k].numpy())
        q[model.n:] = (q[model.n:] + np.pi) % (2 * np.pi) - np.pi
        return q, float((p[k] - tgt).norm()), {"seconds": time.perf_counter() - t0,
                                                "pred_S": float(S[k])}


def neural_ik(nr: NeuralRobot, target, q0, target_dir=None, min_stability=None,
              refine: bool = True, tol: float = 1e-4, n_starts: int = 48,
              iters: int = 40, reg: float = 1e-3, ang_weight: float = 50.0) -> IKResult:
    """Neural IK, optionally refined with the physical model. The returned error is
    always measured with the physical (Cosserat) model.
    Use a small n_starts when tracking a trajectory (q0 = previous solution)."""
    model = nr.model
    target = np.asarray(target, float)
    q, _, info = nr.ik(target, q0, target_dir=target_dir, min_stability=min_stability,
                       n_starts=n_starts, iters=iters, reg=reg, ang_weight=ang_weight)
    if refine:
        # the network's answer is already close: a single-stage local solve suffices
        res = inverse_kinematics(model, target, q0=q, target_dir=target_dir, reg=0.0,
                                 max_restarts=0, min_stability=min_stability, tol=tol)
        if not res.success:
            # the network's guess was not close enough: physics IK with restarts
            res2 = inverse_kinematics(model, target, q0=q, target_dir=target_dir, reg=1e-4,
                                      max_restarts=6, min_stability=min_stability, tol=tol)
            if res2.success or res2.error < res.error:
                res = res2
        st0 = model.forward(q, with_stability=True)
        e0 = float(np.linalg.norm(st0.tip_pos - target))
        if res.error <= e0:
            return res
    st = model.forward(q, with_stability=True)
    err = float(np.linalg.norm(st.tip_pos - target))
    aerr = 0.0 if target_dir is None else direction_error(
        st.tip_R, np.asarray(target_dir) / np.linalg.norm(target_dir))
    ok_s = min_stability is None or (np.isfinite(st.stability)
                                     and st.stability >= min_stability - 1e-3)
    return IKResult(q=q, error=err, angle_error=aerr,
                    success=err < tol and aerr < math.radians(0.1) and st.converged and ok_s,
                    nfev=0, restarts=0, state=st)


# ----------------------------------------------------------------------------
# Save / load
# ----------------------------------------------------------------------------
def tube_signature(model: ConcentricTubeRobot) -> list:
    sig = [[round(t.length, 9), round(t.curved_length, 9), round(t.kappa, 6),
            round(t.od, 9), round(t.id, 9), round(t.E / 1e9, 6), round(t.nu, 6)]
           for t in model.tubes]
    from core.ctr_model import ZERO_BEND_DEG
    sig.append(["zero_bend_deg", ZERO_BEND_DEG])
    if model.loaded:                       # the loads are part of what was learnt
        sig.append(["loads"] + model.loads.signature())
    return sig


def save(path: str, net: NeuralFK, model: ConcentricTubeRobot, report: TrainReport | None,
         meta: dict):
    torch.save({"state_dict": net.state_dict(), "hidden": net.hidden, "layers": net.layers,
                "activation": net.activation,
                "tubes": tube_signature(model), "report": report.__dict__ if report else None,
                "has_dir": net.has_dir, "has_S": net.has_S, "sym": net.sym, "meta": meta},
               path)


def load(path: str, model: ConcentricTubeRobot):
    """Returns (net, report_dict, meta) or raises ValueError if the tubes differ."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["tubes"] != tube_signature(model):
        raise ValueError("The saved network was trained for different tube parameters "
                         "or a different model (loads).")
    net = NeuralFK(model, ck["hidden"], ck["layers"], ck.get("sym", True),
                   ck.get("activation", "SiLU"))
    net.load_state_dict(ck["state_dict"])
    net.has_dir, net.has_S = ck.get("has_dir", True), ck.get("has_S", True)
    net.eval()
    return net, ck.get("report"), ck.get("meta", {})
