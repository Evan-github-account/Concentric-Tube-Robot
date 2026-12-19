"""
Reproduces every number and figure of the paper (paper/main.tex).

    .venv\\Scripts\\python.exe paper\\experiments.py

Writes paper/results.json and paper/figures/*.pdf. Runs on the project code only
(simulation; no hardware needed). Takes several minutes on a laptop CPU.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from core.ctr_model import ConcentricTubeRobot, Tube, Loads, default_tubes  # noqa: E402
from core.ctr_ik import inverse_kinematics  # noqa: E402

FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
COL = ["#e41a1c", "#1f5fd6", "#2ca02c"]
G = 9.81
R = {}


def tubes():
    return default_tubes()


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    plt.close(fig)


def fresh(*models):
    """Independent solve per pose: no warm start from the previous (unrelated) pose."""
    for m in models:
        m._uz_guess[:] = 0.0
        m._x_guess = None


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- E1
def beam_validation():
    """Straight single tube as cantilever vs Euler-Bernoulli small-deflection theory."""
    T = [Tube("a", 0.30, 0.0, 0.0, 0.9e-3, 0.6e-3), Tube("b", 0.20, 0.0, 0.0, 1.5e-3, 1.1e-3),
         Tube("c", 0.10, 0.0, 0.0, 2.2e-3, 1.7e-3)]
    q = np.array([-0.10, -0.199, -0.099, 0, 0, 0])      # tube a exposed 0.20 m
    t, L = T[0], 0.20
    w = 6450.0 * G * np.pi / 4 * (t.od ** 2 - t.id ** 2)
    rows = []
    for name, ld, ref in [
        ("gravity", Loads(gravity=(0, -G, 0)), w * L ** 4 / (8 * t.kb)),
        ("tip force 1 mN", Loads(tip_force=(0, -1e-3, 0)), 1e-3 * L ** 3 / (3 * t.kb)),
        ("tip moment 0.1 N mm", Loads(tip_moment=(1e-4, 0, 0)), 1e-4 * L ** 2 / (2 * t.kb)),
    ]:
        m = ConcentricTubeRobot(T, loads=ld)
        st = m.forward(q)
        d = abs(st.tip_pos[1])
        rows.append({"case": name, "model_mm": d * 1e3, "beam_mm": ref * 1e3,
                     "diff_pct": 100 * (d - ref) / ref})
    # same with a fine grid, to separate discretisation from the base-stub effect
    m = ConcentricTubeRobot(T, ds=2.5e-4, loads=Loads(gravity=(0, -G, 0)))
    rows.append({"case": "gravity, ds = 0.25 mm", "model_mm": abs(m.forward(q).tip_pos[1]) * 1e3,
                 "beam_mm": rows[0]["beam_mm"],
                 "diff_pct": 100 * (abs(m.forward(q).tip_pos[1]) * 1e3 - rows[0]["beam_mm"])
                 / rows[0]["beam_mm"]})
    R["beam"] = rows
    log("E1", rows)


# --------------------------------------------------------------------------- E2
def zero_load_equivalence(n=200):
    D = tubes()
    rng = np.random.default_rng(7)
    dp, dS, nconv = [], [], 0
    for _ in range(n):
        free = ConcentricTubeRobot(D)
        full = ConcentricTubeRobot(D, loads=Loads(gravity=(0, 0, -1e-9)))
        q = free.random_q(rng)
        a, b = free.forward(q, with_stability=True), full.forward(q, with_stability=True)
        if a.converged and b.converged:
            nconv += 1
            dp.append(np.linalg.norm(a.tip_pos - b.tip_pos) * 1e3)
            dS.append(abs(a.stability - b.stability))
    R["equivalence"] = {"n": n, "converged": nconv, "max_tip_diff_mm": float(max(dp)),
                        "max_S_diff": float(max(dS))}
    log("E2", R["equivalence"])


# --------------------------------------------------------------------------- E3
def timing(n_fk=200, n_ik=20):
    D = tubes()
    out = {}
    for key, ld in (("free", None), ("loaded", Loads(gravity=(0, -G, 0)))):
        m = ConcentricTubeRobot(D, loads=ld)
        rng = np.random.default_rng(1)
        m.forward(m.home())                              # JIT warm-up
        qs = [m.random_q(rng) for _ in range(n_fk)]
        t0 = time.perf_counter()
        for q in qs:
            m.forward(q)
        cold = (time.perf_counter() - t0) / n_fk
        q = m.home()
        t0 = time.perf_counter()
        for k in range(n_fk):                            # small steps (slider / IK)
            qk = q.copy()
            qk[3] += 0.005 * k
            m.forward(qk)
        warm = (time.perf_counter() - t0) / n_fk
        # IK: reachable targets from random poses, solved from home
        rng = np.random.default_rng(2)
        tl, errs, succ = [], [], 0
        for _ in range(n_ik):
            qt = m.random_q(rng)
            target = m.forward(qt).tip_pos
            t0 = time.perf_counter()
            r = inverse_kinematics(m, target, q0=m.home())
            tl.append(time.perf_counter() - t0)
            errs.append(r.error * 1e3)
            succ += bool(r.success)
        out[key] = {"fk_cold_ms": cold * 1e3, "fk_warm_ms": warm * 1e3,
                    "ik_median_s": float(np.median(tl)), "ik_max_s": float(np.max(tl)),
                    "ik_success": succ / n_ik, "ik_err_median_mm": float(np.median(errs))}
    R["timing"] = out
    log("E3", out)


# --------------------------------------------------------------------------- E4
def gravity_effect(n=400):
    D = tubes()
    free = ConcentricTubeRobot(D)
    rng = np.random.default_rng(11)
    qs = []
    while len(qs) < n:
        q = free.random_q(rng)
        fresh(free)
        st = free.forward(q, with_stability=True)
        if st.converged and st.stability > 0.5:
            qs.append(q)
    res = {}
    for key, g in (("horizontal", (0, -G, 0)), ("up", (0, 0, -G))):
        m = ConcentricTubeRobot(D, loads=Loads(gravity=g))
        dev, dang, reach = [], [], []
        for q in qs:
            fresh(free, m)
            a = free.forward(q)
            b = m.forward(q)
            dev.append(np.linalg.norm(a.tip_pos - b.tip_pos) * 1e3)
            dang.append(np.degrees(np.arccos(np.clip(a.tip_R[:, 2] @ b.tip_R[:, 2], -1, 1))))
            reach.append(float(a.s[-1]) * 1e3)
        dev, dang = np.array(dev), np.array(dang)
        res[key] = {"mean_mm": float(dev.mean()), "median_mm": float(np.median(dev)),
                    "p95_mm": float(np.percentile(dev, 95)), "max_mm": float(dev.max()),
                    "mean_deg": float(dang.mean()), "max_deg": float(dang.max())}
        res[key + "_raw"] = (dev, np.array(reach))
    R["gravity"] = {k: v for k, v in res.items() if not k.endswith("_raw")}
    log("E4", R["gravity"])

    # histogram + deviation vs. arc length
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.55))
    bins = np.linspace(0, max(res["horizontal_raw"][0].max(), 1), 25)
    ax[0].hist(res["horizontal_raw"][0], bins=bins, color="#7a3db8", alpha=0.8,
               label="horizontal")
    ax[0].hist(res["up_raw"][0], bins=bins, color="#999999", alpha=0.8, label="pointing up")
    ax[0].set_xlabel("tip deviation (mm)")
    ax[0].set_ylabel("poses")
    ax[0].legend(frameon=False)
    ax[1].scatter(res["horizontal_raw"][1], res["horizontal_raw"][0], s=3, c="#7a3db8")
    ax[1].set_xlabel("robot length $d_1$ (mm)")
    ax[1].set_ylabel("deviation (mm)")
    fig.tight_layout(pad=0.3)
    save(fig, "gravity_hist")

    shapes_figure()


def shapes_figure(mag=10.0):
    """Side view (y-z) of three poses, load-free vs. gravity along -y (horizontal
    mounting, insertion axis drawn vertical). The deviation is magnified `mag` times."""
    D = tubes()
    free = ConcentricTubeRobot(D)
    m = ConcentricTubeRobot(D, loads=Loads(gravity=(0, -G, 0)))
    poses = [free.project(np.array([-0.0, -0.0, -0.0, 0.0, 0.0, 0.0])),
             free.home(),
             free.project(np.array([-0.15, -0.09, -0.06, np.pi, np.pi, np.pi]))]
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 2.0), sharey=True)
    for k, q in enumerate(poses):
        fresh(free, m)
        a, b = free.forward(q), m.forward(q)
        Pa = a.p * 1e3
        Pm = Pa + mag * (b.p * 1e3 - Pa)
        for i in reversed(range(3)):
            e = a.tube_end_idx[i] + 1
            ax[k].plot(Pa[:e, 1], Pa[:e, 2], "--", color="0.45", lw=0.8,
                       label="load-free" if i == 0 else None)
            ax[k].plot(Pm[:e, 1], Pm[:e, 2], "-", color=COL[i], lw=0.8 + 0.9 * i,
                       label=(f"gravity (dev. x{mag:g})" if i == 0 else None))
        d = np.linalg.norm(b.tip_pos - a.tip_pos) * 1e3
        ax[k].text(0.05, 0.03, f"tip shift\n{d:.2f} mm", transform=ax[k].transAxes,
                   fontsize=6)
        ax[k].set_xlim(-130, 130)
        ax[k].set_aspect("equal")
        ax[k].set_xlabel("y (mm)")
        ax[k].set_title(f"pose {k + 1}", fontsize=7)
        ax[k].annotate("", xy=(0.62, 0.9), xytext=(0.95, 0.9), xycoords="axes fraction",
                       arrowprops=dict(arrowstyle="->", color="#7a3db8", lw=1.2))
        ax[k].text(0.78, 0.93, "g", transform=ax[k].transAxes, color="#7a3db8", fontsize=7)
    ax[0].set_ylabel("z (mm)")
    ax[1].legend(frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.55), fontsize=5.5)
    fig.tight_layout(pad=0.3)
    save(fig, "shapes")


# --------------------------------------------------------------------------- E5
def symmetry_floor(model, n=150, k=12, seed=5):
    """Lowest RMS tip error any rotation-equivariant model can reach: the part of
    the tip position that does not turn rigidly with a common rotation delta of
    all tubes. For each pose, p_c(delta) = Rz(-delta) tip(alpha + delta); a
    symmetric model predicts one p_c for all delta, at best their mean."""
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        q = model.random_q(rng)
        pc = []
        for d in np.linspace(0, 2 * np.pi, k, endpoint=False):
            qd = q.copy()
            qd[3:] += d
            fresh(model)
            p = model.forward(qd).tip_pos
            c, s_ = np.cos(-d), np.sin(-d)
            pc.append([c * p[0] - s_ * p[1], s_ * p[0] + c * p[1], p[2]])
        pc = np.array(pc) * 1e3
        errs.append(((pc - pc.mean(0)) ** 2).sum(1))
    return float(np.sqrt(np.mean(errs)))


def neural(n=3000, epochs=1000):
    import torch
    from neural import ctr_nn
    torch.manual_seed(0)
    D = tubes()
    out = {}
    cases = [("free", None, True), ("horizontal, symmetric net", Loads(gravity=(0, -G, 0)), True),
             ("horizontal, general net", Loads(gravity=(0, -G, 0)), False)]
    data = {}
    for name, ld, sym in cases:
        m = ConcentricTubeRobot(D, loads=ld)
        key = "free" if ld is None else "horizontal"
        if key not in data:
            t0 = time.perf_counter()
            data[key] = ctr_nn.generate_dataset(m, n, seed=3)
            log(f"E5 data {key}: {len(data[key].x)} samples, {time.perf_counter() - t0:.0f} s")
        net = ctr_nn.NeuralFK(m, 256, 3, sym=sym)
        rep = ctr_nn.train(net, data[key], epochs=epochs)
        nr = ctr_nn.NeuralRobot(m, net)
        Q = np.array([m.x_to_q(x) for x in data[key].x[:500]])
        t0 = time.perf_counter()
        nr.fk_q(Q)
        t_nn = (time.perf_counter() - t0) / len(Q)
        out[name] = {"samples": int(len(data[key].x)), "pos_rmse_mm": rep.pos_rmse_mm,
                     "pos_max_mm": rep.pos_max_mm, "dir_rmse_deg": rep.dir_rmse_deg,
                     "S_rmse": rep.S_rmse, "train_s": rep.seconds,
                     "fk_batched_us": t_nn * 1e6}
        log("E5", name, out[name])
    R["neural"] = out
    R["symmetry_floor_mm"] = {
        "free": symmetry_floor(ConcentricTubeRobot(D)),
        "horizontal": symmetry_floor(ConcentricTubeRobot(D, loads=Loads(gravity=(0, -G, 0)))),
        "up": symmetry_floor(ConcentricTubeRobot(D, loads=Loads(gravity=(0, 0, -G))))}
    log("E5 floor", R["symmetry_floor_mm"])


# --------------------------------------------------------------------------- extra figures
def fig_schematic():
    """Concept figure: tubes, joint variables, frame, arc length, loads (real shape)."""
    from matplotlib.patches import FancyArrowPatch
    D = tubes()
    m = ConcentricTubeRobot(D)
    q = m.project(np.array([-0.16, -0.07, -0.04, np.pi, np.pi, np.pi]))
    st = m.forward(q)
    P = st.p * 1e3
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    # actuation side (s < 0): straight transmissions to the carriages
    for i, b in enumerate(q[:3]):
        z0 = b * 1e3
        ax.plot([0, 0], [z0, 0], color=COL[i], lw=0.8 + 1.6 * i, alpha=0.35)
        ax.plot([-5 - 4 * i, 5 + 4 * i], [z0, z0], color=COL[i], lw=2.4)
        xa = -30 - 16 * i
        ax.annotate("", xy=(xa, z0), xytext=(xa, 0),
                    arrowprops=dict(arrowstyle="<->", color=COL[i], lw=0.7))
        ax.plot([xa, -5 - 4 * i], [z0, z0], ":", color=COL[i], lw=0.5)
        ax.text(xa - 17, z0 / 2 - 6, f"$\\beta_{i + 1}$", color=COL[i], fontsize=7)
    for i in reversed(range(3)):
        e = st.tube_end_idx[i] + 1
        ax.plot(P[:e, 1], P[:e, 2], color=COL[i], lw=0.8 + 1.6 * i,
                label=f"tube {i + 1}")
        ax.plot(P[e - 1, 1], P[e - 1, 2], "o", color=COL[i], ms=3 + i)
    ax.fill_between([-28, 28], -5, 0, color="0.6")
    ax.text(32, 4, "base plate, s = 0", fontsize=6)
    # rotation of every tube at its carriage
    ax.add_patch(FancyArrowPatch((-14, -178), (14, -178), connectionstyle="arc3,rad=-0.6",
                                 arrowstyle="->", mutation_scale=7, lw=0.7))
    ax.text(20, -192, r"$\alpha_i$ (rotation)", fontsize=6.5)
    ax.text(22, -95, "carriages\n(translation $\\beta_i$)", fontsize=6)
    # base frame (y to the right, z up)
    o = np.array([-125.0, 20.0])
    ax.annotate("", xy=(o[0], o[1] + 30), xytext=o, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("", xy=(o[0] + 30, o[1]), xytext=o, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(o[0] - 3, o[1] + 34, "z", fontsize=7)
    ax.text(o[0] + 33, o[1] - 3, "y", fontsize=7)
    ax.text(o[0] - 6, o[1] - 14, "base frame", fontsize=5.5)
    # arc length
    k = int(0.55 * len(P))
    ax.annotate("arc length s", xy=(P[k, 1], P[k, 2]), xytext=(-136, P[k, 2] - 40),
                fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5))
    # tip load and gravity
    tip = P[-1]
    ax.annotate("", xy=(tip[1] + 28, tip[2] - 10), xytext=(tip[1], tip[2]),
                arrowprops=dict(arrowstyle="->", color="#d6336c", lw=1.1))
    ax.text(tip[1] + 6, tip[2] + 10, "tip load F, M", color="#d6336c", fontsize=6)
    ax.annotate("", xy=(-125, 255), xytext=(-85, 255),
                arrowprops=dict(arrowstyle="->", color="#7a3db8", lw=1.4))
    ax.text(-128, 238, "gravity g\n(horizontal mount)", color="#7a3db8", fontsize=6,
            va="top")
    ax.set_aspect("equal")
    ax.set_xlim(-140, 150)
    ax.set_ylim(-205, 290)
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("z (mm)")
    ax.legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.02, 0.74),
              handlelength=1.0)
    fig.tight_layout(pad=0.3)
    save(fig, "schematic")


def fig_flowchart():
    """Forward-solve algorithm of the loaded model."""
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.6)
    boxes = [
        (4.6, 12.0, "joints q, loads (f, F, M)", "#eeeeee"),
        (4.6, 10.6, "warm start from previous solution:\nNewton on n + 5 unknowns", "#dde8f7"),
        (4.6, 8.9, "load-free solve (n unknowns)\n+ static guess for n(0), m(0)", "#dde8f7"),
        (4.6, 7.2, "homotopy: loads and coupling x lambda,\nlambda = 0 -> 1 in 4 (or 12) steps",
         "#dde8f7"),
        (4.6, 5.5, "fallbacks: direct start, random\nbase torsions", "#f3f3f3"),
        (4.6, 3.8, "S = det(dr/dx)", "#e6f2e6"),
        (4.6, 2.1, "S < 0: stable load-free branch\n-> continued to the loads", "#fbe9e7"),
        (4.6, 0.55, "shape p(s), R(s), m(s), n(s), S", "#eeeeee"),
    ]
    for x, y, t, c in boxes:
        ax.text(x, y, t, ha="center", va="center", fontsize=6.3,
                bbox=dict(boxstyle="round,pad=0.35", fc=c, ec="0.3", lw=0.6))
    ys = [b[1] for b in boxes]
    for j, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
        ax.annotate("", xy=(4.6, b + 0.55), xytext=(4.6, a - 0.5),
                    arrowprops=dict(arrowstyle="->", lw=0.7))
        if j in (1, 2, 3):
            ax.text(4.75, (a + b) / 2 - 0.05, "not converged", fontsize=5.3, color="#cf222e",
                    va="center")
    # converged: jump to the stability step
    xr = 8.7
    for y0, x0 in ((10.6, 7.55), (8.9, 7.1), (7.2, 8.0)):
        ax.plot([x0, xr], [y0, y0], color="#1a7f37", lw=0.6)
    ax.annotate("", xy=(6.1, 3.8), xytext=(xr, 3.8),
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#1a7f37"))
    ax.plot([xr, xr], [10.6, 3.8], color="#1a7f37", lw=0.6)
    ax.text(xr + 0.15, 7.2, "converged", fontsize=5.5, color="#1a7f37", rotation=90,
            va="center")
    ax.text(4.75, 2.95, "if S < 0", fontsize=5.3, color="#cf222e", va="center")
    fig.tight_layout(pad=0.2)
    save(fig, "flowchart")


def fig_beam_sweep():
    """Tip deflection vs. tip force: model vs. linear beam theory (large deflection)."""
    T = [Tube("a", 0.30, 0.0, 0.0, 0.9e-3, 0.6e-3), Tube("b", 0.20, 0.0, 0.0, 1.5e-3, 1.1e-3),
         Tube("c", 0.10, 0.0, 0.0, 2.2e-3, 1.7e-3)]
    q = np.array([-0.10, -0.199, -0.099, 0, 0, 0])
    t, L = T[0], 0.20
    Fs = np.linspace(0, 0.04, 21)
    w, ang = [], []
    m = ConcentricTubeRobot(T, loads=Loads(tip_force=(0, -1e-9, 0)))
    for F in Fs:
        m.loads = Loads(tip_force=(0, -max(F, 1e-9), 0))
        st = m.forward(q)
        w.append(-st.tip_pos[1] * 1e3)
        ang.append(np.degrees(np.arctan2(-st.tip_R[1, 2], st.tip_R[2, 2])))
    lin = Fs * L ** 3 / (3 * t.kb) * 1e3
    R["beam_sweep"] = {"F_N": Fs.tolist(), "model_mm": w, "linear_mm": lin.tolist()}
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    ax.plot(Fs * 1e3, lin, "--", color="0.4", lw=1, label="linear beam $FL^3/3EI$")
    ax.plot(Fs * 1e3, w, "-", color=COL[0], lw=1.2, label="loaded Cosserat model")
    ax.set_xlabel("tip force F (mN)")
    ax.set_ylabel("tip deflection (mm)")
    ax2 = ax.twinx()
    ax2.plot(Fs * 1e3, ang, ":", color=COL[1], lw=1, label="tip angle (right axis)")
    ax2.set_ylabel("tip angle (deg)", color=COL[1])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    save(fig, "beam_sweep")
    log("beam sweep", w[-1], lin[-1])


def fig_mounting(n=60):
    """Gravity-induced tip deviation vs. mounting angle (0 = pointing up, 90 = horizontal,
    180 = pointing down); median and 90 % band over random stable poses."""
    D = tubes()
    free = ConcentricTubeRobot(D)
    rng = np.random.default_rng(21)
    qs = []
    while len(qs) < n:
        q = free.random_q(rng)
        fresh(free)
        st = free.forward(q, with_stability=True)
        if st.converged and st.stability > 0.5:
            qs.append(q)
    base = []
    for q in qs:
        fresh(free)
        base.append(free.forward(q).tip_pos)
    angs = np.arange(0, 181, 15)
    med, lo, hi = [], [], []
    for a in angs:
        g = G * np.array([0.0, -np.sin(np.radians(a)), -np.cos(np.radians(a))])
        m = ConcentricTubeRobot(D, loads=Loads(gravity=tuple(g)))
        d = []
        for q, p0 in zip(qs, base):
            fresh(m)
            d.append(np.linalg.norm(m.forward(q).tip_pos - p0) * 1e3)
        d = np.array(d)
        med.append(np.median(d))
        lo.append(np.percentile(d, 5))
        hi.append(np.percentile(d, 95))
    R["mounting"] = {"angle_deg": angs.tolist(), "median_mm": med, "p5_mm": lo, "p95_mm": hi}
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    ax.fill_between(angs, lo, hi, color="#7a3db8", alpha=0.2, lw=0, label="5-95 %")
    ax.plot(angs, med, color="#7a3db8", lw=1.2, label="median")
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xticklabels(["0\nup", "45", "90\nhorizontal", "135", "180\ndown"])
    ax.set_xlabel("mounting angle (deg)")
    ax.set_ylabel("tip deviation (mm)")
    ax.legend(frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, "mounting")
    log("mounting", dict(zip(angs.tolist(), np.round(med, 3).tolist())))


def fig_stability_sweep():
    """S and tip deviation while tube 2 is rotated through 360 deg (curved sections of tubes
    1 and 2 overlapping), load-free vs. gravity along -y and -x."""
    D = tubes()
    beta = [-0.12, -0.02, -0.06]
    a2 = np.linspace(0, 2 * np.pi, 181)
    cases = [("load-free", None, "0.2", "-"), ("gravity -y", Loads(gravity=(0, -G, 0)), COL[0], "-"),
             ("gravity -x", Loads(gravity=(-G, 0, 0)), COL[1], "--")]
    out = {}
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.5), sharex=True,
                           gridspec_kw={"height_ratios": [1.4, 1]})
    tips = {}
    for name, ld, c, ls in cases:
        m = ConcentricTubeRobot(D, loads=ld)
        S, P = [], []
        for a in a2:                                  # a sweep: warm start is intended
            q = m.project(np.array(beta + [0.0, a, 0.0]))
            st = m.forward(q, with_stability=True)
            S.append(st.stability)
            P.append(st.tip_pos * 1e3)
        S, P = np.array(S), np.array(P)
        tips[name] = P
        k = int(np.argmin(S))
        out[name] = {"S_min": float(S.min()), "at_deg": float(np.degrees(a2[k]))}
        ax[0].plot(np.degrees(a2), S, ls, color=c, lw=1.6 if ld is None else 1.0,
                   label=name, zorder=1 if ld is None else 2)
    for name, _, c, ls in cases[1:]:
        ax[1].plot(np.degrees(a2), np.linalg.norm(tips[name] - tips["load-free"], axis=1), ls,
                   color=c, lw=1, label=name)
    ax[0].axhline(0.5, color="#d48806", lw=0.6, ls=":")
    ax[0].text(255, 0.58, "near-snap threshold", fontsize=5.5, color="#d48806")
    ax[0].set_ylabel("stability S")
    ax[0].legend(frameon=False, fontsize=6, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    ax[1].set_ylabel("tip dev. (mm)")
    ax[1].set_xlabel(r"rotation of tube 2, $\alpha_2$ (deg)")
    ax[1].set_xticks([0, 90, 180, 270, 360])
    fig.tight_layout(pad=0.3)
    save(fig, "stability_sweep")
    R["stability_sweep"] = out
    log("stability sweep", out)


def fig_workspace(n=1200):
    """Workspace (x-z and x-y projections) colored by the gravity-induced tip deviation,
    horizontal mounting (gravity -y)."""
    D = tubes()
    free = ConcentricTubeRobot(D)
    m = ConcentricTubeRobot(D, loads=Loads(gravity=(0, -G, 0)))
    rng = np.random.default_rng(31)
    P, dv = [], []
    while len(P) < n:
        q = free.random_q(rng)
        fresh(free, m)
        a = free.forward(q, with_stability=True)
        if not (a.converged and a.stability > 0.5):
            continue
        b = m.forward(q, with_stability=True)   # same stable branch as a
        P.append(a.tip_pos * 1e3)
        dv.append(np.linalg.norm(b.tip_pos - a.tip_pos) * 1e3)
    P, dv = np.array(P), np.array(dv)
    o = np.argsort(dv)
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.0), layout="constrained")
    sc = ax[0].scatter(P[o, 1], P[o, 2], c=dv[o], s=2, cmap="viridis", vmin=0,
                       vmax=np.percentile(dv, 99))
    ax[1].scatter(P[o, 0], P[o, 1], c=dv[o], s=2, cmap="viridis", vmin=0,
                  vmax=np.percentile(dv, 99))
    ax[0].set_xlabel("y (mm)")
    ax[0].set_ylabel("z (mm)")
    ax[1].set_xlabel("x (mm)")
    ax[1].set_ylabel("y (mm)")
    for a in ax:
        a.set_aspect("equal")
    cb = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("tip deviation (mm)")
    ax[0].set_title("side view", fontsize=7)
    ax[1].set_title("top view (g along -y)", fontsize=7)
    save(fig, "workspace")
    R["workspace"] = {"n": int(n), "mean_mm": float(dv.mean()), "max_mm": float(dv.max())}
    log("workspace", R["workspace"])


def extra_figures():
    fig_schematic()
    fig_flowchart()
    fig_beam_sweep()
    fig_mounting()
    fig_stability_sweep()
    fig_workspace()


def main():
    t0 = time.perf_counter()
    only = sys.argv[1:]          # e.g. "gravity neural" to rerun parts (merged into results)
    path = os.path.join(HERE, "results.json")
    if only and os.path.exists(path):
        with open(path) as f:
            R.update(json.load(f))
    steps = {"beam": beam_validation, "equivalence": zero_load_equivalence,
             "timing": timing, "gravity": gravity_effect, "neural": neural,
             "figures": extra_figures}
    for k, fn in steps.items():
        if not only or k in only:
            fn()
    R["total_s"] = time.perf_counter() - t0
    R["tubes"] = [{"L_mm": t.length * 1e3, "Lc_mm": t.curved_length * 1e3,
                   "r_mm": 1e3 / t.kappa, "od_mm": t.od * 1e3, "id_mm": t.id * 1e3,
                   "E_GPa": t.E / 1e9} for t in tubes()]
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(R, f, indent=2, default=float)
    log("done", R["total_s"])


if __name__ == "__main__":
    main()
