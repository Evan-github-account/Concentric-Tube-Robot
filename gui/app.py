"""
Concentric Tube Robot (3 tubes, 6 DOF) - single-window GUI

Tabs (left)                                     3D view (right, shared)
  Tube Config - tube parameters (saved to data/tubes.json) + snapping design check
  Model       - load-free Cosserat model, or full Cosserat model with gravity and a
                tip load (saved to data/model.json)
  Forward     - 3 translations + 3 rotations
  Inverse     - target position, optional tip direction
  Trajectory  - line / square / circle / helix, optional constant tip direction
  Insertion   - user-defined confined space (channel), clearance, follow-the-leader
                insertion planning, deployment-strategy check
  Workspace   - reachable tip positions (point cloud), incl. stability map
  Neural      - neural-network FK (trained on the Cosserat model) and neural IK
The stability measure S of the current configuration is shown under the plot.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from core.ctr_model import (ConcentricTubeRobot, Tube, Loads, Wall, default_tubes,  # noqa: E402
                            pair_stability_report, stability_label, STABILITY_WARN)
from core.ctr_ik import (inverse_kinematics, track_step, direction_from_angles,  # noqa: E402
                         angles_from_direction)
from core import ctr_datagen  # noqa: E402
from core import ctr_insert  # noqa: E402
from core import parallel as ctr_parallel  # noqa: E402
from neural import ctr_nn  # noqa: E402
from neural.ctr_nn import neural_ik  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
CONFIG = os.path.join(DATA_DIR, "tubes.json")
MODEL_CONFIG = os.path.join(DATA_DIR, "model.json")
CHANNEL_FILE = os.path.join(DATA_DIR, "channel.json")
G = 9.81
# gravity direction presets, in the robot base frame (z = insertion direction)
GRAVITY_PRESETS = {
    "Pointing up (gravity -z)": (0.0, 0.0, -G),
    "Pointing down (gravity +z)": (0.0, 0.0, G),
    "Horizontal, gravity +x": (G, 0.0, 0.0),
    "Horizontal, gravity -x": (-G, 0.0, 0.0),
    "Horizontal, gravity +y": (0.0, G, 0.0),
    "Horizontal, gravity -y": (0.0, -G, 0.0),
    "Custom": None,
}
NN_FILE = os.path.join(DATA_DIR, "nn_model.pt")
NN_SETTINGS_FILE = os.path.join(DATA_DIR, "nn_settings.json")

# Neural settings: group -> [(key, label, type, default, min, max)]
# type "choice:<a>|<b>" = combobox; "seed" = int or empty (= random)
NN_SETTINGS_SPEC = {
    "Training data": [
        ("data_seed", "Random seed (empty = random)", "seed", "", 0, 2 ** 31 - 1),
    ],
    "Parallel computing (all model computations)": [
        ("cpu_workers", f"CPU processes (0 = auto = {ctr_parallel.default_workers()}, 1 = off)",
         int, 0, 0, 256),
    ],
    "Network (MLP)": [
        ("hidden", "Hidden units per layer", int, 256, 8, 4096),
        ("layers", "Hidden layers", int, 3, 1, 12),
        ("activation", "Activation", "choice:" + "|".join(ctr_nn.ACTIVATIONS), "SiLU",
         None, None),
    ],
    "Training": [
        ("epochs", "Epochs", int, 300, 1, 100000),
        ("batch", "Batch size", int, 512, 8, 65536),
        ("lr", "Learning rate", float, 2e-3, 1e-7, 1.0),
        ("scheduler", "LR schedule (plateau = automatic)",
         "choice:" + "|".join(ctr_nn.SCHEDULERS), "plateau", None, None),
        ("lr_final_ratio", "Final / minimum LR ÷ initial LR", float, 0.001, 0.0, 1.0),
        ("plateau_patience", "Plateau: epochs without improvement", int, 10, 1, 10000),
        ("plateau_factor", "Plateau: LR reduction factor", float, 0.5, 0.01, 0.99),
        ("early_stop", "Early stop after N epochs w/o gain (0 = off)", int, 0, 0, 100000),
        ("keep_best", "Keep best validation weights (1/0)", int, 1, 0, 1),
        ("loss", "Loss function", "choice:" + "|".join(ctr_nn.LOSSES), "huber", None, None),
        ("huber_delta", "Huber delta (standardised)", float, 0.1, 1e-4, 10.0),
        ("weight_decay", "Weight decay", float, 0.0, 0.0, 1.0),
        ("val_frac", "Validation fraction", float, 0.1, 0.01, 0.5),
        ("w_pos", "Loss weight: position", float, 1.0, 0.0, 100.0),
        ("w_dir", "Loss weight: direction", float, 0.5, 0.0, 100.0),
        ("w_S", "Loss weight: stability S", float, 0.2, 0.0, 100.0),
        ("train_seed", "Random seed", int, 0, 0, 2 ** 31 - 1),
    ],
    "Neural IK": [
        ("n_starts", "Starting points (single target)", int, 48, 1, 1024),
        ("n_starts_track", "Starting points (trajectory)", int, 4, 1, 1024),
        ("ik_iters", "Levenberg-Marquardt iterations", int, 40, 1, 1000),
        ("ik_reg", "Regularisation to previous q", float, 1e-3, 0.0, 10.0),
        ("ik_ang_weight", "Direction weight (mm / rad)", float, 50.0, 0.0, 1e4),
        ("ik_tol_mm", "Refine tolerance (mm)", float, 0.1, 1e-6, 10.0),
    ],
}
NN_DEFAULTS = {k: d for g in NN_SETTINGS_SPEC.values() for k, _, _, d, _, _ in g}


def load_nn_settings() -> dict:
    cfg = dict(NN_DEFAULTS)
    try:
        with open(NN_SETTINGS_FILE, encoding="utf-8") as f:
            saved = json.load(f)
        cfg.update({k: v for k, v in saved.items() if k in cfg})
    except (OSError, ValueError):
        pass
    return cfg
SOLVERS = ("Physics model", "Neural network", "Neural + refine")
COLORS = ["#e41a1c", "#1f5fd6", "#2ca02c"]   # inner red, middle blue, outer green
# Drawn widths are exaggerated so the three tubes are easy to tell apart;
# the outer tubes are semi-transparent so the tubes inside them stay visible.
TUBE_STYLE = [
    {"lw": 3.0, "alpha": 1.0, "ms": 6},    # tube 1 (inner)
    {"lw": 7.0, "alpha": 0.65, "ms": 8},   # tube 2 (middle)
    {"lw": 12.0, "alpha": 0.50, "ms": 10},  # tube 3 (outer)
]
TUBE_NAMES = ["Tube 1 (inner)", "Tube 2 (middle)", "Tube 3 (outer)"]
MM = 1e3
GRAY = "gray"
TIP_AXIS_COLORS = ("#e41a1c", "#4daf4a", "#377eb8")   # tip frame X / Y / Z
STAB_COLORS = {"stable": "#1a7f37", "near snap": "#d48806", "UNSTABLE": "#cf222e",
               "unknown": "gray"}

# (key, label) - lengths in mm, modulus in GPa
PARAMS = [
    ("length", "Total length (mm)"),
    ("curved_length", "Curved length (mm)"),
    ("radius", "Curvature radius (mm)"),
    ("od", "Outer diameter (mm)"),
    ("id", "Inner diameter (mm)"),
    ("E", "Young's modulus (GPa)"),
]


# ----------------------------------------------------------------------------
# Tube <-> display values
# ----------------------------------------------------------------------------
def tube_to_display(t: Tube) -> dict:
    return {
        "length": t.length * MM,
        "curved_length": t.curved_length * MM,
        "radius": (1.0 / t.kappa) * MM if t.kappa > 0 else 0.0,
        "od": t.od * MM,
        "id": t.id * MM,
        "E": t.E * 1e-9,
    }


def display_to_tube(name: str, v: dict) -> Tube:
    return Tube(name, length=v["length"] / MM, curved_length=v["curved_length"] / MM,
                kappa=(MM / v["radius"]) if v["radius"] > 0 else 0.0,
                od=v["od"] / MM, id=v["id"] / MM, E=v["E"] * 1e9)


def check_tubes(vals: list[dict]) -> list[str]:
    errs = []
    for i, v in enumerate(vals):
        n = TUBE_NAMES[i]
        for key, label in PARAMS:
            if key == "radius":
                if v[key] < 0:
                    errs.append(f"{n}: curvature radius must be >= 0 (0 = straight tube).")
            elif v[key] <= 0:
                errs.append(f"{n}: {label} must be > 0.")
        if v["curved_length"] > v["length"]:
            errs.append(f"{n}: curved length cannot exceed total length.")
        if v["id"] >= v["od"]:
            errs.append(f"{n}: inner diameter must be smaller than outer diameter.")
    for i in range(len(vals) - 1):
        a, b = vals[i], vals[i + 1]
        if a["length"] < b["length"]:
            errs.append(f"{TUBE_NAMES[i]} must be at least as long as {TUBE_NAMES[i + 1]}.")
        if a["od"] > b["id"]:
            errs.append(f"{TUBE_NAMES[i]} OD ({a['od']:g} mm) must fit inside "
                        f"{TUBE_NAMES[i + 1]} ID ({b['id']:g} mm).")
    return errs


def load_tubes() -> list[Tube]:
    if os.path.exists(CONFIG):
        try:
            with open(CONFIG, encoding="utf-8") as f:
                vals = json.load(f)
            if len(vals) == 3 and not check_tubes(vals):
                return [display_to_tube(TUBE_NAMES[i], v) for i, v in enumerate(vals)]
        except (ValueError, KeyError, TypeError):
            pass
    return default_tubes()


def load_model_config() -> dict:
    """{'loaded': bool, 'preset': str, 'gravity': [3] m/s^2, 'density': kg/m^3,
        'tip_force': [3] N, 'tip_moment': [3] N mm}"""
    cfg = {"loaded": False, "preset": "Horizontal, gravity -y", "gravity": [0.0, -G, 0.0],
           "density": 6450.0, "tip_force": [0.0, 0.0, 0.0], "tip_moment": [0.0, 0.0, 0.0]}
    if os.path.exists(MODEL_CONFIG):
        try:
            with open(MODEL_CONFIG, encoding="utf-8") as f:
                d = json.load(f)
            for k in cfg:
                if k in d:
                    cfg[k] = d[k]
        except (ValueError, TypeError):
            pass
    return cfg


def loads_from_config(cfg: dict) -> Loads | None:
    if not cfg["loaded"]:
        return None
    return Loads(gravity=tuple(float(v) for v in cfg["gravity"]),
                 density=float(cfg["density"]),
                 tip_force=tuple(float(v) for v in cfg["tip_force"]),
                 tip_moment=tuple(float(v) * 1e-3 for v in cfg["tip_moment"]))   # N mm -> N m


def entry_row(parent, row, label, values, width=8):
    """Label + several numeric entries on one grid row. Returns the StringVars."""
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=1)
    vars_ = []
    for j, v in enumerate(values):
        var = tk.StringVar(value=str(v))
        ttk.Entry(parent, textvariable=var, width=width, justify="right").grid(
            row=row, column=j + 1, padx=2, pady=1)
        vars_.append(var)
    return vars_


def read_floats(vars_):
    return [float(v.get()) for v in vars_]


def _wrap(q, n):
    """Rotations wrapped to [-pi, pi) (for the sliders)."""
    q = np.array(q, float)
    q[n:] = (q[n:] + np.pi) % (2 * np.pi) - np.pi
    return q


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Concentric Tube Robot - 3 tubes / 6 DOF")
        self.model_cfg = load_model_config()
        self.model = ConcentricTubeRobot(load_tubes(), loads=loads_from_config(self.model_cfg))
        self.model_free = ConcentricTubeRobot(self.model.tubes)   # for the load effect
        self.nn_cfg = load_nn_settings()
        ctr_parallel.set_workers(self.nn_cfg["cpu_workers"])
        ctr_parallel.warm_up()     # start the worker processes in the background now
        self.q = self.model.home()
        self.target = None        # IK target position (m)
        self.target_dir = None    # IK target direction (unit vector)
        self.path = None          # trajectory target points (N,3) m
        self.traced = []          # traced tip positions (m)
        self.traj_results = []    # list of IKResult
        self.traj_dirs = None
        self._job = None          # pending Tk after() job
        self.ws_pts = None        # workspace samples (N,3) mm
        self.ws_val = None        # colour values of the samples
        self.ws_theta = self.ws_S = None
        self.traj_smin_val = None
        self._traj_t0 = None
        self.nn_ds = None          # neural dataset
        self.nn_net = None
        self.nn_robot = None
        self.nn_report = None
        self._nn_thread = None
        self._nn_stop = threading.Event()
        self._nn_prog = {}
        self.ws_scatter = None
        self._ws_job = None
        self.channel = None        # confined space (ctr_insert.Channel)
        self.model_wall = None     # model with the rigid channel wall (wall-guided mode)
        self._chan_wall = None     # its wireframe (mm)
        self.ins_results = []      # planned insertion (list of InsertStep)
        self.ins_q0 = None
        self._ins_job = None
        self._wp_sel = None        # selected waypoint index
        self._wp_drag = None       # waypoint being dragged in a 2D view
        self._wp_undo = []         # previous waypoint arrays (mm)
        self._ax2d = []            # (axes, i, j) of the 2D views
        self._zoom2d = {}          # (i, j) -> (xlim, ylim) set with the mouse wheel

        left = ttk.Frame(root, padding=6)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(root, padding=4)
        right.grid(row=0, column=1, sticky="nsew")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.nb = ttk.Notebook(left)
        self.nb.pack(fill="both", expand=True)
        self._build_tube_tab()
        self._build_model_tab()
        self._build_fk_tab()
        self._build_ik_tab()
        self._build_traj_tab()
        self._build_ins_tab()
        self._build_ws_tab()
        self._build_nn_tab()
        self._build_plot(right)

        self._update_slider_ranges()
        self._set_sliders(self.q)
        self._traj_defaults()
        self.redraw()
        self._nn_try_load(quiet=True)

    def _tab(self, title):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text=title)
        return f

    # ======================= 1. tube parameters =======================
    def _build_tube_tab(self):
        box = self._tab(" Tube Config ")
        for j, name in enumerate(TUBE_NAMES):
            tk.Label(box, text=name, fg=COLORS[j], font=("Segoe UI", 9, "bold")).grid(
                row=0, column=j + 1, padx=3)
        self.tube_vars = [{} for _ in range(3)]
        for r, (key, label) in enumerate(PARAMS, start=1):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", padx=(0, 6))
            for j in range(3):
                var = tk.StringVar()
                ttk.Entry(box, textvariable=var, width=9, justify="right").grid(
                    row=r, column=j + 1, padx=3, pady=2)
                self.tube_vars[j][key] = var
        r = len(PARAMS) + 1
        ttk.Label(box, text="Curved part is at the distal end of each tube.\n"
                            "Curvature radius 0 = straight tube.\n"
                            "Inner tube must be longest and fit inside the next tube.",
                  foreground=GRAY, justify="left").grid(row=r, column=0, columnspan=4,
                                                         sticky="w", pady=(6, 0))
        btns = ttk.Frame(box)
        btns.grid(row=r + 1, column=0, columnspan=4, pady=(10, 0))
        ttk.Button(btns, text="Apply", command=self.apply_tubes).pack(side="left", padx=4)
        ttk.Button(btns, text="Restore defaults",
                   command=self.restore_defaults).pack(side="left", padx=4)
        chk = ttk.LabelFrame(box, text=" Snapping check (worst case) ", padding=6)
        chk.grid(row=r + 2, column=0, columnspan=4, sticky="ew", pady=(12, 0))
        self.design_info = tk.StringVar()
        ttk.Label(chk, textvariable=self.design_info, font=("Consolas", 9),
                  justify="left").pack(anchor="w")
        self.design_status = tk.Label(chk, text="", font=("Segoe UI", 9, "bold"),
                                      justify="left")
        self.design_status.pack(anchor="w", pady=(4, 0))
        ttk.Label(chk, text="Index = (Ls/L) * lambda * tan(lambda); a tube pair can never\n"
                            "snap if index < 1 (curved parts overlapping, 180 deg apart).\n"
                            "Lower it with less curvature, shorter overlap, shorter\n"
                            "straight sections or torsionally stiffer tubes.",
                  foreground=GRAY, justify="left").pack(anchor="w", pady=(4, 0))
        self._fill_tube_entries(self.model.tubes)
        self._update_design_check()

    def _update_design_check(self):
        """Pairwise elastic-stability design test of the current tube set."""
        rep_ = pair_stability_report(self.model.tubes)
        lines = [f"{'pair':<8}{'lambda':>8}{'Ls/L':>8}{'index':>9}   result"]
        for r in rep_:
            i, j = r["pair"]
            idx = "inf" if not np.isfinite(r["index"]) else f"{r['index']:.2f}"
            lines.append(f"{i + 1} + {j + 1:<4}{r['lambda']:8.3f}{r['ls_over_l']:8.2f}{idx:>9}"
                         f"   {'ok' if r['stable'] else 'CAN SNAP'}")
        self.design_info.set("\n".join(lines))
        bad = [f"{r['pair'][0] + 1}+{r['pair'][1] + 1}" for r in rep_ if not r["stable"]]
        if bad:
            self.design_status.config(
                text=f"Snapping possible for tube pair(s) {', '.join(bad)}.\n"
                     "Use 'Avoid near-snap' in Inverse / Trajectory.", fg=STAB_COLORS["UNSTABLE"])
        else:
            self.design_status.config(text="Design is stable for all rotations.",
                                      fg=STAB_COLORS["stable"])
        return bad

    def _fill_tube_entries(self, tubes):
        for j, t in enumerate(tubes):
            for key, val in tube_to_display(t).items():
                self.tube_vars[j][key].set(f"{val:g}")

    def apply_tubes(self):
        try:
            vals = [{k: float(self.tube_vars[j][k].get()) for k, _ in PARAMS}
                    for j in range(3)]
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter numbers in every field.")
            return
        errs = check_tubes(vals)
        if errs:
            messagebox.showerror("Invalid tube parameters", "\n".join(errs))
            return
        self.stop_traj()
        tubes = [display_to_tube(TUBE_NAMES[i], v) for i, v in enumerate(vals)]
        self.model = ConcentricTubeRobot(tubes, loads=loads_from_config(self.model_cfg))
        self.model_free = ConcentricTubeRobot(tubes)
        self._ins_update_wall()
        with open(CONFIG, "w", encoding="utf-8") as f:
            json.dump(vals, f, indent=2)
        self.q = self.model.home()
        self.target = self.target_dir = self.path = None
        self.traced, self.traj_results = [], []
        self._cancel_ws()
        self.ws_pts = self.ws_val = None
        self.ws_info.set("")
        self._init_scene()
        self._update_slider_ranges()
        self._set_sliders(self.q)
        self.ik_result.set("")
        self.traj_result.set("")
        self._traj_defaults()
        self.redraw()
        self.status.set("Tube parameters applied and saved to data/tubes.json.")
        self._nn_reset()
        self._nn_try_load(quiet=True)
        bad = self._update_design_check()
        if bad:
            messagebox.showwarning(
                "Snapping possible",
                f"Tube pair(s) {', '.join(bad)} can snap (elastic instability) when their "
                "curved sections overlap and are rotated far apart.\n\n"
                "The parameters were applied. Watch the stability indicator under the plot, "
                "or enable 'Avoid near-snap' for IK and trajectories.")

    def restore_defaults(self):
        self._fill_tube_entries(default_tubes())
        self.apply_tubes()

    # ======================= model (loads) =======================
    def _build_model_tab(self):
        box = self._tab(" Model ")
        c = self.model_cfg
        self.mdl_loaded = tk.BooleanVar(value=bool(c["loaded"]))
        ttk.Radiobutton(box, text="Cosserat, load-free (Rucker / Dupont 2010) - fast",
                        variable=self.mdl_loaded, value=False,
                        command=self._model_widgets).grid(row=0, column=0, columnspan=4,
                                                          sticky="w")
        ttk.Radiobutton(box, text="Cosserat with external loads (Rucker, Jones & Webster "
                                  "2010):\ngravity + tip force / moment - about 2x slower",
                        variable=self.mdl_loaded, value=True,
                        command=self._model_widgets).grid(row=1, column=0, columnspan=4,
                                                          sticky="w", pady=(2, 8))
        ld = self.mdl_frame = ttk.LabelFrame(box, text=" Loads (robot base frame) ", padding=6)
        ld.grid(row=2, column=0, columnspan=4, sticky="ew")
        ttk.Label(ld, text="Mounting").grid(row=0, column=0, sticky="w")
        self.mdl_preset = tk.StringVar(value=c["preset"] if c["preset"] in GRAVITY_PRESETS
                                       else "Custom")
        cb = ttk.Combobox(ld, textvariable=self.mdl_preset, values=list(GRAVITY_PRESETS),
                          state="readonly", width=27)
        cb.grid(row=0, column=1, columnspan=3, sticky="w", padx=2)
        cb.bind("<<ComboboxSelected>>", self._model_preset)
        for j, h in enumerate(("x", "y", "z")):
            ttk.Label(ld, text=h, foreground=GRAY).grid(row=1, column=1 + j)
        self.mdl_g = entry_row(ld, 2, "Gravity (m/s^2)", [f"{v:g}" for v in c["gravity"]])
        self.mdl_f = entry_row(ld, 3, "Tip force (N)", [f"{v:g}" for v in c["tip_force"]])
        self.mdl_m = entry_row(ld, 4, "Tip moment (N mm)", [f"{v:g}" for v in c["tip_moment"]])
        self.mdl_rho = entry_row(ld, 5, "Tube density (kg/m^3)", [f"{c['density']:g}"])[0]
        for v in self.mdl_g:
            v.trace_add("write", lambda *_: self._model_custom())
        ttk.Label(ld, text="Base frame: z = insertion direction at the base plate (the\n"
                           "3D view's z axis). Gravity acts on all tubes; the tip load\n"
                           "acts at the distal end of tube 1. Nitinol ~ 6450 kg/m^3.",
                  foreground=GRAY, justify="left").grid(row=6, column=0, columnspan=4,
                                                         sticky="w", pady=(6, 0))
        ttk.Button(box, text="Apply", command=self.apply_model).grid(row=3, column=0,
                                                                     sticky="w", pady=(8, 0))
        ttk.Label(box, text="IK, trajectories and the workspace use the selected model.\n"
                            "A neural network belongs to the model it was trained with\n"
                            "(retrain after a change). With gravity across z the network\n"
                            "does not assume rotational symmetry. Measured data from a\n"
                            "robot that is not vertical should be used with such a model.",
                  foreground=GRAY, justify="left").grid(row=4, column=0, columnspan=4,
                                                         sticky="w", pady=(10, 0))
        self._model_widgets()

    def _model_widgets(self):
        on = self.mdl_loaded.get()
        for w in self.mdl_frame.winfo_children():
            if isinstance(w, ttk.Combobox):
                w.configure(state="readonly" if on else "disabled")
            elif isinstance(w, ttk.Entry):
                w.configure(state="normal" if on else "disabled")

    def _model_preset(self, _evt=None):
        g = GRAVITY_PRESETS.get(self.mdl_preset.get())
        if g is not None:
            self._setting_preset = True
            for v, x in zip(self.mdl_g, g):
                v.set(f"{x:g}")
            self._setting_preset = False

    def _model_custom(self):
        if getattr(self, "_setting_preset", False):
            return
        try:
            g = tuple(float(v.get()) for v in self.mdl_g)
        except ValueError:
            return
        for name, pg in GRAVITY_PRESETS.items():
            if pg is not None and np.allclose(g, pg):
                self.mdl_preset.set(name)
                return
        self.mdl_preset.set("Custom")

    def apply_model(self):
        try:
            cfg = {"loaded": bool(self.mdl_loaded.get()), "preset": self.mdl_preset.get(),
                   "gravity": read_floats(self.mdl_g), "density": float(self.mdl_rho.get()),
                   "tip_force": read_floats(self.mdl_f), "tip_moment": read_floats(self.mdl_m)}
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter numbers in every field.")
            return
        if cfg["density"] < 0:
            messagebox.showerror("Invalid input", "The density must be >= 0.")
            return
        self.stop_traj()
        self._cancel_ws()
        self.model_cfg = cfg
        self.model = ConcentricTubeRobot(self.model.tubes, loads=loads_from_config(cfg))
        self._ins_update_wall()
        with open(MODEL_CONFIG, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        # results of the old model are no longer valid
        self.traced, self.traj_results = [], []
        self.ws_pts = self.ws_val = None
        self.ws_info.set("")
        self.ik_result.set("")
        self.traj_result.set("")
        self._init_scene()
        self.redraw()
        # the network belongs to a model; the training data are kept
        self._nn_stop.set()
        self.nn_net = self.nn_robot = self.nn_report = None
        self.nn_train_info.set("No network.")
        self._nn_cfg_refresh()
        self.nn_bench_info.set("")
        self._nn_plot_loss([], [])
        self._nn_try_load(quiet=True)
        note = ("" if self.model.loaded or not cfg["loaded"]
                else "  (all loads are zero - same as load-free)")
        self.status.set(f"Model: {self.model.model_name}{note}. Saved to data/model.json.")

    # ======================= 2. forward kinematics =======================
    def _build_fk_tab(self):
        box = self._tab(" Forward ")
        self.scales = []
        for i in range(6):
            lin = i < 3
            tk.Label(box, text=(f"Translation {i + 1} (mm)" if lin
                                else f"Rotation {i - 2} (deg)"),
                     fg=COLORS[i % 3]).grid(row=i, column=0, sticky="w")
            s = tk.Scale(box, orient="horizontal", length=220, resolution=0.1,
                         command=self.on_slider)
            if not lin:
                s.configure(from_=-180, to=180)
            # - / + buttons; holding a button repeats the step
            for col, sign, txt in ((1, -1, "\u2212"), (3, 1, "+")):
                tk.Button(box, text=txt, width=2, repeatdelay=400, repeatinterval=80,
                          command=lambda i=i, sg=sign: self.jog_joint(i, sg)).grid(
                    row=i, column=col, padx=1, sticky="s", pady=(0, 2))
            s.grid(row=i, column=2)
            self.scales.append(s)
        st = ttk.Frame(box)
        st.grid(row=6, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Label(st, text="Step  translation (mm)").pack(side="left")
        self.fk_step_mm = tk.StringVar(value="1")
        ttk.Entry(st, textvariable=self.fk_step_mm, width=5, justify="right").pack(
            side="left", padx=(2, 10))
        ttk.Label(st, text="rotation (deg)").pack(side="left")
        self.fk_step_deg = tk.StringVar(value="5")
        ttk.Entry(st, textvariable=self.fk_step_deg, width=5, justify="right").pack(
            side="left", padx=2)
        ttk.Button(box, text="Home", command=self.go_home).grid(
            row=7, column=0, columnspan=4, pady=(8, 0))
        ttk.Label(box, text="Translation = position of each tube's base (<= 0).\n"
                            "Tubes cannot collide; limits are enforced automatically.\n"
                            "- / + move one joint by the step (hold to repeat).\n\n"
                            f"Stability S (under the plot): S < 0 unstable, S < {STABILITY_WARN:g}\n"
                            "close to snapping. Try overlapping the curved parts of\n"
                            "tubes 1 and 2 and rotating tube 2 past 180 deg.",
                  foreground=GRAY, justify="left").grid(row=8, column=0, columnspan=4,
                                                         sticky="w", pady=(8, 0))

    def jog_joint(self, i, sign):
        """Move joint i by one step (sign +-1); rotations wrap at +-180 deg."""
        try:
            step = abs(float(self.fk_step_mm.get() if i < 3 else self.fk_step_deg.get()))
        except ValueError:
            self.status.set("Step must be a number.")
            return
        step = max(step, 0.1)              # slider resolution
        q = self.q.copy()
        if i < 3:
            q[i] += sign * step / MM
        else:
            q[i] = (q[i] + sign * math.radians(step) + math.pi) % (2 * math.pi) - math.pi
        qp = self.model.project(q)
        if np.allclose(qp, self.q):
            self.status.set(f"{'Translation' if i < 3 else 'Rotation'} "
                            f"{i % 3 + 1}: at the limit.")
            return
        self.q = qp
        self._set_sliders(qp)
        self.redraw()

    def _update_slider_ranges(self):
        for i in range(3):
            lo = (self.model.min_exposed - self.model.L[i]) * MM
            self.scales[i].configure(from_=round(lo, 1), to=0.0)

    def _display_values(self, q):
        return np.round(np.concatenate([q[:3] * MM, np.degrees(q[3:])]), 1)

    def _set_sliders(self, q):
        for s, v in zip(self.scales, self._display_values(q)):
            s.set(v)

    def on_slider(self, _=None):
        vals = np.array([s.get() for s in self.scales], float)
        if np.allclose(vals, self._display_values(self.q), atol=0.051):
            return  # programmatic update, nothing changed
        q = np.concatenate([vals[:3] / MM, np.radians(vals[3:])])
        qp = self.model.project(q)
        self.q = qp
        if not np.allclose(qp, q):
            self._set_sliders(qp)
        self.redraw()

    def go_home(self):
        self.q = self.model.home()
        self._set_sliders(self.q)
        self.redraw()

    # ======================= 3. inverse kinematics =======================
    def _build_ik_tab(self):
        box = self._tab(" Inverse ")
        self.ik_pos = entry_row(box, 0, "Target x y z (mm)", (20, -40, 170))
        self.use_dir = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Also match tip direction", variable=self.use_dir,
                        command=self._toggle_ik_dir).grid(row=1, column=0, columnspan=4,
                                                          sticky="w", pady=(8, 2))
        self.ik_dir = entry_row(box, 2, "   theta, phi (deg)", (40, -90))
        self._ik_dir_entries = box.grid_slaves(row=2)
        ttk.Label(box, text="   theta = angle from +z axis, phi = azimuth from +x axis",
                  foreground=GRAY).grid(row=3, column=0, columnspan=4, sticky="w")
        self.ik_avoid, self.ik_smin = self._avoid_row(box, 4)
        self.ik_solver = self._solver_row(box, 5)
        btns = ttk.Frame(box)
        btns.grid(row=6, column=0, columnspan=4, pady=(10, 0))
        ttk.Button(btns, text="Solve IK", command=self.solve_ik).pack(side="left", padx=4)
        ttk.Button(btns, text="Use current tip",
                   command=self.use_current_tip).pack(side="left", padx=4)
        ttk.Button(btns, text="Clear target",
                   command=self.clear_target).pack(side="left", padx=4)
        self._build_jog(box, 7)
        self.ik_result = tk.StringVar()
        ttk.Label(box, textvariable=self.ik_result, font=("Consolas", 9),
                  justify="left").grid(row=8, column=0, columnspan=4, sticky="w",
                                       pady=(10, 0))
        self._toggle_ik_dir()

    JOG_DIRS = {"up": (0, 0, 1), "down": (0, 0, -1), "left": (-1, 0, 0),
                "right": (1, 0, 0), "forward": (0, 1, 0), "back": (0, -1, 0)}

    def _build_jog(self, parent, row):
        """Buttons that move the IK target by one step along +-x, +-y, +-z and solve.
        Holding a button repeats the step."""
        f = ttk.LabelFrame(parent, text=" Jog tip (moves the target and solves IK) ",
                           padding=6)
        f.grid(row=row, column=0, columnspan=4, sticky="we", pady=(10, 0))
        top = ttk.Frame(f)
        top.grid(row=0, column=0, columnspan=5, sticky="w")
        ttk.Label(top, text="Step (mm)").pack(side="left")
        self.jog_step = tk.StringVar(value="2")
        ttk.Combobox(top, textvariable=self.jog_step, width=5, justify="right",
                     values=("0.1", "0.5", "1", "2", "5", "10")).pack(side="left", padx=4)

        def btn(text, key, r, c):
            tk.Button(f, text=text, width=10, repeatdelay=400, repeatinterval=150,
                      command=lambda: self.jog(key)).grid(row=r, column=c, padx=2, pady=2)

        btn("↑ Forward +y", "forward", 1, 1)
        btn("← Left -x", "left", 2, 0)
        btn("Right +x →", "right", 2, 2)
        btn("↓ Back -y", "back", 3, 1)
        ttk.Separator(f, orient="vertical").grid(row=1, column=3, rowspan=3, sticky="ns",
                                                 padx=8)
        btn("▲ Up +z", "up", 1, 4)
        btn("▼ Down -z", "down", 3, 4)
        ttk.Label(f, text="Directions as in the default 3D view (x right, y into the "
                  "screen, z up).", foreground=GRAY).grid(row=4, column=0, columnspan=5,
                                                          sticky="w", pady=(4, 0))

    def jog(self, key):
        try:
            step = float(self.jog_step.get()) / MM
            d = direction_from_angles(*read_floats(self.ik_dir)) if self.use_dir.get() else None
            smin = self._min_stab(self.ik_avoid, self.ik_smin)
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter numbers.")
            return
        self.stop_traj()
        tip = self.model.forward(self.q).tip_pos
        # Continue from the previous target if it was reached (no drift of the other axes),
        # otherwise from where the tip actually is.
        base = (self.target if self.target is not None
                and np.linalg.norm(self.target - tip) < 1e-4 else tip)
        p = base + step * np.asarray(self.JOG_DIRS[key], float)
        try:
            t0 = time.perf_counter()
            res = self._ik(self.ik_solver.get(), p, self.q, target_dir=d, min_stability=smin,
                           track_from=tip)
            dt = time.perf_counter() - t0
        except RuntimeError as e:
            messagebox.showerror("IK", str(e))
            return
        for var, v in zip(self.ik_pos, p * MM):
            var.set(f"{v:.2f}")
        self._show_ik(p, d, res, dt)

    def _solver_row(self, parent, row):
        f = ttk.Frame(parent)
        f.grid(row=row, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Label(f, text="IK solver").pack(side="left")
        var = tk.StringVar(value=SOLVERS[0])
        ttk.Combobox(f, textvariable=var, values=SOLVERS, state="readonly",
                     width=16).pack(side="left", padx=6)
        return var

    def _ik(self, solver, target, q0, target_dir=None, min_stability=None, track_from=None,
            model=None, nn_robot=None):
        """Dispatch to the selected IK solver. Returns an IKResult (errors are always
        measured with the physical model). model / nn_robot: private copies for a
        background thread (the model keeps warm-start state)."""
        model = self.model if model is None else model
        nn_robot = self.nn_robot if nn_robot is None else nn_robot
        if solver == SOLVERS[0]:
            if track_from is not None:
                return track_step(model, track_from, target, q0, target_dir=target_dir,
                                  min_stability=min_stability)
            return inverse_kinematics(model, target, q0=q0, target_dir=target_dir,
                                      reg=1e-3, min_stability=min_stability)
        if nn_robot is None:
            raise RuntimeError("No trained network. Train or load one in the Neural tab.")
        if self._nn_thread is not None and self._nn_thread.is_alive():
            raise RuntimeError("The Neural tab is busy (generating / training).")
        return neural_ik(nn_robot, target, q0, target_dir=target_dir,
                         min_stability=min_stability, refine=(solver == SOLVERS[2]),
                         **self._nn_ik_kwargs(track=track_from is not None))

    def _nn_ik_kwargs(self, track=False):
        c = self.nn_cfg
        return {"n_starts": c["n_starts_track"] if track else c["n_starts"],
                "iters": c["ik_iters"], "reg": c["ik_reg"],
                "ang_weight": c["ik_ang_weight"], "tol": c["ik_tol_mm"] / MM}

    def _avoid_row(self, parent, row):
        """Checkbox + entry: 'Avoid near-snap configurations, S >= value'."""
        var = tk.BooleanVar(value=False)
        f = ttk.Frame(parent)
        f.grid(row=row, column=0, columnspan=4, sticky="w", pady=(8, 0))
        ttk.Checkbutton(f, text="Avoid near-snap configurations,  S >=",
                        variable=var).pack(side="left")
        smin = tk.StringVar(value=f"{STABILITY_WARN:g}")
        ttk.Entry(f, textvariable=smin, width=6, justify="right").pack(side="left", padx=4)
        return var, smin

    @staticmethod
    def _min_stab(var, smin):
        return float(smin.get()) if var.get() else None

    def _toggle_ik_dir(self):
        state = "normal" if self.use_dir.get() else "disabled"
        for w in self._ik_dir_entries:
            if isinstance(w, ttk.Entry):
                w.configure(state=state)

    def use_current_tip(self):
        st = self.model.forward(self.q)
        for var, v in zip(self.ik_pos, st.tip_pos * MM):
            var.set(f"{v:.2f}")
        th, ph = angles_from_direction(st.tip_R[:, 2])
        self.ik_dir[0].set(f"{th:.2f}")
        self.ik_dir[1].set(f"{ph:.2f}")

    def clear_target(self):
        self.target = self.target_dir = None
        self.ik_result.set("")
        self.redraw()

    def solve_ik(self):
        try:
            p = np.array(read_floats(self.ik_pos)) / MM
            d = direction_from_angles(*read_floats(self.ik_dir)) if self.use_dir.get() else None
            smin = self._min_stab(self.ik_avoid, self.ik_smin)
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter numbers.")
            return
        self.stop_traj()
        self._busy("Solving IK ...")
        try:
            t0 = time.perf_counter()
            res = self._ik(self.ik_solver.get(), p, self.q, target_dir=d, min_stability=smin)
            dt = time.perf_counter() - t0
        except RuntimeError as e:
            messagebox.showerror("IK", str(e))
            return
        finally:
            self._busy(None)
        self._show_ik(p, d, res, dt)

    def _show_ik(self, p, d, res, dt):
        self.target, self.target_dir = p, d
        self.q = res.q
        self._set_sliders(self.q)
        self.redraw()
        b = ", ".join(f"{v:.2f}" for v in res.q[:3] * MM)
        a = ", ".join(f"{v:.1f}" for v in np.degrees(res.q[3:]))
        msg = (f"{'Reached' if res.success else 'NOT reachable - closest solution shown'}\n"
               f"position error : {res.error * MM:.4f} mm")
        if d is not None:
            msg += f"\nangle error    : {math.degrees(res.angle_error):.4f} deg"
        S = res.state.stability
        msg += (f"\nsolver         : {self.ik_solver.get()} ({dt * 1e3:.0f} ms)"
                f"\nstability S    : {S:.3f} ({stability_label(S)})"
                f"\ntranslation    : [{b}] mm\nrotation       : [{a}] deg")
        self.ik_result.set(msg)
        self.status.set("IK done. (The Forward tab sliders show the joint values.)")

    # ======================= 4. trajectory =======================
    def _build_traj_tab(self):
        box = self._tab(" Trajectory ")
        ttk.Label(box, text="Shape").grid(row=0, column=0, sticky="w")
        self.shape = tk.StringVar(value="Circle")
        cb = ttk.Combobox(box, textvariable=self.shape, state="readonly", width=8,
                          values=("Line", "Square", "Circle", "Helix"))
        cb.grid(row=0, column=1, sticky="w", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda _: self._toggle_shape())

        def shape_frame(name):
            f = ttk.Frame(box)
            f.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
            self.shape_frames[name] = f
            return f

        self.shape_frames = {}
        tilt_note = "Tilt 0 = shape in a horizontal plane"

        f = shape_frame("Line")
        self.l_start = entry_row(f, 0, "Start x y z (mm)", (0, 0, 0))
        self.l_end = entry_row(f, 1, "End x y z (mm)", (0, 0, 0))
        self.l_back = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Go and come back", variable=self.l_back).grid(
            row=2, column=0, sticky="w")

        f = shape_frame("Square")
        self.s_center = entry_row(f, 0, "Center x y z (mm)", (0, 0, 0))
        self.s_side = entry_row(f, 1, "Side length (mm)", (30,))
        self.s_tilt = entry_row(f, 2, "Tilt about x (deg)", (30,))
        ttk.Label(f, text=tilt_note, foreground=GRAY).grid(row=3, column=0, columnspan=4,
                                                           sticky="w")

        f = shape_frame("Circle")
        self.c_center = entry_row(f, 0, "Center x y z (mm)", (0, 0, 0))
        self.c_radius = entry_row(f, 1, "Radius (mm)", (20,))
        self.c_tilt = entry_row(f, 2, "Tilt about x (deg)", (30,))
        ttk.Label(f, text=tilt_note, foreground=GRAY).grid(row=3, column=0, columnspan=4,
                                                           sticky="w")

        f = shape_frame("Helix")
        self.h_center = entry_row(f, 0, "Bottom center x y z (mm)", (0, 0, 0))
        self.h_radius = entry_row(f, 1, "Radius (mm)", (12,))
        self.h_pitch = entry_row(f, 2, "Pitch (mm per turn)", (8,))
        self.h_turns = entry_row(f, 3, "Turns", (3,))
        self.h_tilt = entry_row(f, 4, "Axis tilt about x (deg)", (0,))
        ttk.Label(f, text="Tilt 0 = helix axis along +z", foreground=GRAY).grid(
            row=5, column=0, columnspan=4, sticky="w")

        com = ttk.Frame(box)
        com.grid(row=2, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.n_pts = entry_row(com, 0, "Number of points", (60,))
        self.traj_use_dir = tk.BooleanVar(value=False)
        ttk.Checkbutton(com, text="Keep tip direction constant",
                        variable=self.traj_use_dir,
                        command=self._toggle_traj_dir).grid(row=1, column=0, columnspan=4,
                                                            sticky="w", pady=(6, 2))
        self.traj_dir = entry_row(com, 2, "   theta, phi (deg)", (0, 0))
        self._traj_dir_entries = com.grid_slaves(row=2)
        ttk.Label(com, text="   Fixing the direction makes the reachable\n"
                            "   workspace much smaller (try radius ~12 mm).",
                  foreground=GRAY, justify="left").grid(row=3, column=0, columnspan=4,
                                                        sticky="w")
        self.traj_avoid, self.traj_smin = self._avoid_row(com, 4)
        self.traj_solver = self._solver_row(com, 5)

        btns = ttk.Frame(box)
        btns.grid(row=3, column=0, columnspan=4, pady=(10, 0))
        ttk.Button(btns, text="Reset to home tip",
                   command=self._traj_defaults).grid(row=0, column=0, padx=3, pady=2)
        ttk.Button(btns, text="Preview path",
                   command=self.preview_path).grid(row=0, column=1, padx=3, pady=2)
        ttk.Button(btns, text="Run", command=self.run_traj).grid(row=0, column=2, padx=3,
                                                                  pady=2)
        ttk.Button(btns, text="Stop", command=self.stop_traj).grid(row=1, column=0, padx=3,
                                                                    pady=2)
        ttk.Button(btns, text="Replay", command=self.replay_traj).grid(row=1, column=1,
                                                                        padx=3, pady=2)
        ttk.Button(btns, text="Joint plot", command=self.joint_plot).grid(row=1, column=2,
                                                                           padx=3, pady=2)
        ttk.Button(btns, text="Clear", command=self.clear_traj).grid(row=2, column=1,
                                                                      padx=3, pady=2)
        ttk.Button(btns, text="Export motor CSV",
                   command=self.export_traj_motor).grid(row=2, column=2, padx=3, pady=2)
        self.traj_result = tk.StringVar()
        ttk.Label(box, textvariable=self.traj_result, font=("Consolas", 9),
                  justify="left").grid(row=4, column=0, columnspan=4, sticky="w",
                                       pady=(10, 0))
        self._toggle_shape()
        self._toggle_traj_dir()

    def _toggle_shape(self):
        for name, f in self.shape_frames.items():
            if name == self.shape.get():
                f.grid()
            else:
                f.grid_remove()

    def _toggle_traj_dir(self):
        state = "normal" if self.traj_use_dir.get() else "disabled"
        for w in self._traj_dir_entries:
            if isinstance(w, ttk.Entry):
                w.configure(state=state)

    def _traj_defaults(self):
        """Fill trajectory fields from the home tip pose of the current tubes."""
        st = self.model.forward(self.model.home())
        tip = st.tip_pos * MM
        c = tip + np.array([0.0, 0.0, 10.0])
        for vars_ in (self.c_center, self.s_center):
            for var, v in zip(vars_, c):
                var.set(f"{v:.1f}")
        for var, v in zip(self.h_center, tip + np.array([0.0, 0.0, -5.0])):
            var.set(f"{v:.1f}")
        for var, v in zip(self.l_start, tip + np.array([-15.0, 0.0, 0.0])):
            var.set(f"{v:.1f}")
        for var, v in zip(self.l_end, tip + np.array([15.0, 0.0, 20.0])):
            var.set(f"{v:.1f}")
        th, ph = angles_from_direction(st.tip_R[:, 2])
        self.traj_dir[0].set(f"{th:.1f}")
        self.traj_dir[1].set(f"{ph:.1f}")

    def _make_path(self):
        n = int(float(self.n_pts[0].get()))
        if n < 2:
            raise ValueError
        def tilted(local, tilt_var):
            """Rotate local (N,3) offsets about x by the tilt angle."""
            a = math.radians(float(tilt_var[0].get()))
            Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)],
                           [0, math.sin(a), math.cos(a)]])
            return local @ Rx.T

        shape = self.shape.get()
        if shape == "Circle":
            c = np.array(read_floats(self.c_center))
            r = float(self.c_radius[0].get())
            t = np.linspace(0, 2 * np.pi, n)
            local = np.stack([r * np.cos(t), r * np.sin(t), np.zeros(n)], axis=1)
            pts = c + tilted(local, self.c_tilt)
        elif shape == "Square":
            c = np.array(read_floats(self.s_center))
            h = 0.5 * float(self.s_side[0].get())
            corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h], [-h, -h]])
            u = np.linspace(0, 4, n)          # position along the perimeter (sides)
            k = np.minimum(u.astype(int), 3)
            xy = corners[k] + (u - k)[:, None] * (corners[k + 1] - corners[k])
            local = np.column_stack([xy, np.zeros(n)])
            pts = c + tilted(local, self.s_tilt)
        elif shape == "Helix":
            c = np.array(read_floats(self.h_center))
            r = float(self.h_radius[0].get())
            pitch = float(self.h_pitch[0].get())
            turns = float(self.h_turns[0].get())
            t = np.linspace(0, 2 * np.pi * turns, n)
            local = np.stack([r * np.cos(t), r * np.sin(t), pitch * t / (2 * np.pi)], axis=1)
            pts = c + tilted(local, self.h_tilt)
        else:  # Line
            a, b = np.array(read_floats(self.l_start)), np.array(read_floats(self.l_end))
            if self.l_back.get():
                s = 0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, n))
            else:
                s = np.linspace(0, 1, n)
            pts = a + s[:, None] * (b - a)
        return pts / MM

    def preview_path(self):
        try:
            self.path = self._make_path()
        except ValueError:
            messagebox.showerror("Invalid input", "Please check the trajectory fields.")
            return
        self.traced = []
        self.redraw()

    def run_traj(self):
        try:
            self.path = self._make_path()
            d = (direction_from_angles(*read_floats(self.traj_dir))
                 if self.traj_use_dir.get() else None)
            self.traj_smin_val = self._min_stab(self.traj_avoid, self.traj_smin)
        except ValueError:
            messagebox.showerror("Invalid input", "Please check the trajectory fields.")
            return
        self.stop_traj()
        if self.traj_solver.get() != SOLVERS[0] and self.nn_robot is None:
            messagebox.showerror("Trajectory", "No trained network. Train or load one in "
                                               "the Neural tab.")
            return
        self.target = self.target_dir = None
        self.traj_dirs = d
        self._traj_t0 = time.perf_counter()
        self.traced, self.traj_results = [], []
        self.traj_result.set("")
        self._start_traj_worker()

    def _start_traj_worker(self):
        """Solve the trajectory in a background thread (on a private copy of the model);
        the GUI thread only draws the new points, so the window stays responsive."""
        solver, path = self.traj_solver.get(), self.path.copy()
        d, smin, q_start = self.traj_dirs, self.traj_smin_val, self.q.copy()
        model = self.model.clone()
        nr = (ctr_nn.NeuralRobot(model, self.nn_net)
              if solver != SOLVERS[0] and self.nn_net is not None else None)
        stop = self._traj_stop = threading.Event()
        out, box = [], {}            # list.append is thread-safe

        def work():
            try:
                q, p_prev = q_start, model.forward(q_start).tip_pos
                for k in range(len(path)):
                    if stop.is_set():
                        return
                    res = self._ik(solver, path[k], q, target_dir=d, min_stability=smin,
                                   track_from=p_prev, model=model, nn_robot=nr)
                    out.append(res)
                    q, p_prev = res.q, path[k]
            except Exception as e:   # reported in the GUI thread
                box["error"] = e

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def poll():
            new = out[len(self.traj_results):]
            if new:
                self.traj_results.extend(new)
                self.traced.extend(r.state.tip_pos for r in new)
                self.q = new[-1].q
                self._set_sliders(self.q)
                self.redraw()
                k = len(self.traj_results)
                ok = sum(r.success for r in self.traj_results)
                self.status.set(f"Trajectory: point {k}/{len(path)}  "
                                f"error {new[-1].error * MM:.4f} mm   reached {ok}/{k}")
            if th.is_alive() or len(self.traj_results) < len(out):
                self._job = self.root.after(40, poll)
                return
            self._job = None
            if "error" in box:
                self._traj_summary()
                messagebox.showerror("Trajectory", str(box["error"]))
            else:
                self._traj_summary()

        self._job = self.root.after(40, poll)

    def _traj_summary(self):
        R = self.traj_results
        if not R:
            return
        Q = np.array([r.q for r in R])
        dQ = np.abs(np.diff(np.unwrap(Q, axis=0), axis=0)) if len(R) > 1 else np.zeros((1, 6))
        # tracking error: achieved tip vs. target path (only the points solved so far)
        diff = (np.array([r.state.tip_pos for r in R]) - self.path[:len(R)]) * MM
        err = np.linalg.norm(diff, axis=1)
        rmse = math.sqrt(np.mean(err ** 2))
        rmse_xyz = np.sqrt(np.mean(diff ** 2, axis=0))
        msg = (f"Reached        : {sum(r.success for r in R)}/{len(R)} points\n"
               f"Position RMSE  : {rmse:.4e} mm\n"
               f"  x / y / z    : {rmse_xyz[0]:.2e} / {rmse_xyz[1]:.2e} / "
               f"{rmse_xyz[2]:.2e} mm\n"
               f"Max pos error  : {err.max():.4e} mm\n")
        if self.traj_dirs is not None:
            ang = np.degrees([r.angle_error for r in R])
            msg += (f"Direction RMSE : {math.sqrt(np.mean(ang ** 2)):.4e} deg\n"
                    f"Max dir error  : {ang.max():.4e} deg\n")
        S = np.array([r.state.stability for r in R])
        msg += (f"Max joint step : {dQ[:, :3].max() * MM:.2f} mm, "
                f"{math.degrees(dQ[:, 3:].max()):.2f} deg\n"
                f"Min stability S: {np.nanmin(S):.3f}  "
                f"({int(np.sum(S < STABILITY_WARN))} near-snap points)\n"
                f"Solver         : {self.traj_solver.get()}"
                + (f", {time.perf_counter() - self._traj_t0:.1f} s"
                   if getattr(self, "_traj_t0", None) else ""))
        self.traj_result.set(msg)
        self.status.set("Trajectory finished.")

    def stop_traj(self):
        if getattr(self, "_traj_stop", None) is not None:
            self._traj_stop.set()            # background solver ends after its current point
        if self._job is not None:
            self.root.after_cancel(self._job)
            self._job = None
            self._traj_summary()
            self.status.set("Stopped.")

    def replay_traj(self):
        if not self.traj_results:
            messagebox.showinfo("Replay", "Run a trajectory first.")
            return
        self.stop_traj()
        self.traced = []

        def step(k):
            if k >= len(self.traj_results):
                self._job = None
                self.status.set("Replay finished.")
                return
            r = self.traj_results[k]
            self.q = r.q
            self.traced.append(r.state.tip_pos)
            self._set_sliders(self.q)
            self.redraw()
            self._job = self.root.after(60, step, k + 1)

        step(0)

    def joint_plot(self):
        R = self.traj_results
        if not R:
            messagebox.showinfo("Joint plot", "Run a trajectory first.")
            return
        Q = np.array([r.q for r in R])
        E = np.array([r.error for r in R]) * MM
        k = np.arange(len(R))
        win = tk.Toplevel(self.root)
        win.title("Trajectory - joint values and errors")
        fig = Figure(figsize=(7, 8.5))
        a1, a2, a3, a4 = (fig.add_subplot(411), fig.add_subplot(412), fig.add_subplot(413),
                          fig.add_subplot(414))
        S = np.array([r.state.stability for r in R])
        a4.plot(k, S, "g.-", label="stability S")
        a4.axhline(STABILITY_WARN, color="orange", ls="--", lw=0.8, label="near-snap limit")
        a4.axhline(0, color="r", ls="--", lw=0.8, label="unstable")
        a4.set_ylabel("S")
        for i in range(3):
            a1.plot(k, Q[:, i] * MM, color=COLORS[i], label=f"Translation {i + 1}")
            a2.plot(k, np.degrees(np.unwrap(Q[:, 3 + i])), color=COLORS[i],
                    label=f"Rotation {i + 1}")
        a3.semilogy(k, np.maximum(E, 1e-9), "k.-", label="position error")
        title = f"Position RMSE = {math.sqrt(np.mean(E ** 2)):.3e} mm"
        if self.traj_dirs is not None:
            A_ = np.degrees([r.angle_error for r in R])
            title += f",  direction RMSE = {math.sqrt(np.mean(A_ ** 2)):.3e} deg"
        a3.set_title(title, fontsize=9)
        if self.traj_dirs is not None:
            A = np.degrees([r.angle_error for r in R])
            a3.semilogy(k, np.maximum(A, 1e-9), "m.-", label="direction error (deg)")
        a1.set_ylabel("mm")
        a2.set_ylabel("deg")
        a3.set_ylabel("error (mm / deg)")
        a4.set_xlabel("trajectory point")
        for a in (a1, a2, a3, a4):
            a.grid(alpha=0.3)
            a.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)

    def export_traj_motor(self):
        """Write the solved joint values as a motor sequence CSV (motor window -> Load CSV).

        Columns beta1_mm..alpha3_deg (unwrapped rotations, so the rotary axes do not jump
        by 360 deg), speed_pct (empty = global speed), dwell_s, plus the target / achieved
        tip and error for reference (ignored by the motor window)."""
        R = self.traj_results
        if not R:
            messagebox.showinfo("Export", "Run a trajectory first.")
            return
        if self._job is not None:
            messagebox.showinfo("Export", "Wait until the trajectory has finished (or Stop).")
            return
        n_fail = sum(not r.success for r in R)
        if n_fail and not messagebox.askokcancel(
                "Export", f"{n_fail} of {len(R)} points were not reached.\nExport anyway?"):
            return
        path = filedialog.asksaveasfilename(
            title="Export motor sequence", initialdir=DATA_DIR,
            initialfile=f"traj_{self.shape.get().lower()}_motor.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        Q = np.array([r.q for r in R])
        lin = Q[:, :3] * MM
        rot = np.degrees(np.unwrap(Q[:, 3:], axis=0))
        tip = np.array([r.state.tip_pos for r in R]) * MM
        tgt = self.path[:len(R)] * MM
        head = ["beta1_mm", "beta2_mm", "beta3_mm", "alpha1_deg", "alpha2_deg", "alpha3_deg",
                "speed_pct", "dwell_s", "target_x_mm", "target_y_mm", "target_z_mm",
                "tip_x_mm", "tip_y_mm", "tip_z_mm", "error_mm", "S", "reached"]
        try:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(",".join(head) + "\n")
                for k, r in enumerate(R):
                    row = ([f"{v:.4f}" for v in lin[k]] + [f"{v:.4f}" for v in rot[k]]
                           + ["", "0"]
                           + [f"{v:.4f}" for v in tgt[k]] + [f"{v:.4f}" for v in tip[k]]
                           + [f"{r.error * MM:.6f}", f"{r.state.stability:.4f}",
                              "1" if r.success else "0"])
                    f.write(",".join(row) + "\n")
        except OSError as e:
            messagebox.showerror("Export", str(e))
            return
        self.status.set(f"{len(R)} trajectory points exported to {path} "
                        f"(motor window -> Multi-point sequence -> Load CSV).")

    def clear_traj(self):
        """Remove the trajectory, the traced tip path and the results."""
        self.stop_traj()
        self.path = None
        self.traced, self.traj_results = [], []
        self.traj_dirs = None
        self.traj_result.set("")
        self.status.set("Trajectory cleared.")
        self.redraw()

    # ======================= 5. insertion into a confined space =======================
    def _build_ins_tab(self):
        box = self._tab(" Insertion ")
        ch = ttk.LabelFrame(box, text="Confined space (channel)", padding=6)
        ch.grid(row=0, column=0, columnspan=4, sticky="ew")
        f = ttk.Frame(ch)
        f.grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(f, text="Preset").pack(side="left")
        self.ins_preset = tk.StringVar(value=ctr_insert.PRESETS[0])
        ttk.Combobox(f, textvariable=self.ins_preset, values=ctr_insert.PRESETS,
                     state="readonly", width=11).pack(side="left", padx=3)
        ttk.Label(f, text="radius (mm)").pack(side="left")
        self.ins_radius = tk.StringVar(value=f"{ctr_insert.DEMO_RADIUS_MM:g}")
        ttk.Entry(f, textvariable=self.ins_radius, width=5, justify="right").pack(
            side="left", padx=3)
        ttk.Button(f, text="Load", width=6, command=self.ins_load_preset).pack(side="left")
        ttk.Label(ch, text="Waypoints, one per line:  x  y  z  r   (mm, base frame;\n"
                           "r = channel radius; 3 values = preset radius)",
                  foreground=GRAY, justify="left").grid(row=1, column=0, columnspan=4,
                                                        sticky="w", pady=(4, 0))
        tf = ttk.Frame(ch)
        tf.grid(row=2, column=0, columnspan=4, sticky="ew")
        self.ins_text = tk.Text(tf, width=36, height=7, font=("Consolas", 9), wrap="none")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.ins_text.yview)
        self.ins_text.configure(yscrollcommand=sb.set)
        self.ins_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.ins_smooth = tk.BooleanVar(value=True)
        ttk.Checkbutton(ch, text="Smooth (spline through the waypoints)",
                        variable=self.ins_smooth).grid(row=3, column=0, columnspan=4,
                                                       sticky="w")
        ef = ttk.Frame(ch)
        ef.grid(row=5, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.ins_edit = tk.BooleanVar(value=False)
        ttk.Checkbutton(ef, text="Edit waypoints with the mouse", variable=self.ins_edit,
                        command=self._ins_toggle_edit).pack(side="left")
        ttk.Button(ef, text="Undo", width=6, command=self.ins_undo).pack(side="left",
                                                                         padx=(6, 1))
        ttk.Button(ef, text="Delete selected", command=self.ins_delete_selected).pack(
            side="left", padx=1)
        ttk.Label(ch, text="2D views: left click = add (into the nearest segment;\n"
                           "the hidden coordinate is interpolated), drag = move,\n"
                           "right click = delete, wheel = zoom.\n"
                           "3D view: click = select, right click = delete.",
                  foreground=GRAY, justify="left").grid(row=6, column=0, columnspan=4,
                                                        sticky="w")
        self.ins_text.tag_configure("wpsel", background="#ffe08a")
        rw = ttk.Frame(ch)
        rw.grid(row=7, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.ins_rigid = tk.BooleanVar(value=False)
        ttk.Checkbutton(rw, text="Rigid wall: contact forces (wall-guided)",
                        variable=self.ins_rigid,
                        command=self._ins_rigid_changed).pack(side="left")
        ttk.Label(rw, text=" l0 (mm)").pack(side="left")
        self.ins_l0 = tk.StringVar(value="10")
        e = ttk.Entry(rw, textvariable=self.ins_l0, width=4, justify="right")
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda _e: self._ins_rigid_changed())
        ttk.Button(rw, text="Contact plot", command=self.ins_contact_plot).pack(
            side="left", padx=(6, 0))
        ttk.Label(ch, text="On: the robot may touch the wall and is guided by it (the\n"
                           "model includes the contact forces; all views and the\n"
                           "planner use it). l0: wall model length, smaller = stiffer\n"
                           "wall (less penetration) but slower / harder to solve.",
                  foreground=GRAY, justify="left").grid(row=8, column=0, columnspan=4,
                                                        sticky="w")
        bf = ttk.Frame(ch)
        bf.grid(row=4, column=0, columnspan=4, sticky="w", pady=(2, 0))
        for c, (txt, cmd) in enumerate((("Apply", self.ins_apply_channel),
                                        ("Import CSV", self.ins_import_csv),
                                        ("Save as", self.ins_save_channel),
                                        ("Hide", self.ins_hide_channel))):
            ttk.Button(bf, text=txt, width=9, command=cmd).grid(row=0, column=c, padx=1)

        pl = ttk.LabelFrame(box, text="Insertion planner", padding=6)
        pl.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self.ins_depth = entry_row(pl, 0, "Insertion depth along channel (mm)", (0,), width=7)
        self.ins_steps = entry_row(pl, 1, "Steps", (80,), width=7)
        self.ins_margin = entry_row(pl, 2, "Safety margin to the wall (mm)", (0.5,), width=7)
        self.ins_wc = entry_row(pl, 3, "Weight: keep body centred", (0.3,), width=7)
        self.ins_wf = entry_row(pl, 4, "Weight: follow-the-leader", (0.5,), width=7)
        self.ins_from = tk.StringVar(value="retracted")
        rf = ttk.Frame(pl)
        rf.grid(row=5, column=0, columnspan=4, sticky="w")
        ttk.Label(rf, text="Start").pack(side="left")
        ttk.Radiobutton(rf, text="retracted", value="retracted",
                        variable=self.ins_from).pack(side="left", padx=3)
        ttk.Radiobutton(rf, text="current pose", value="current",
                        variable=self.ins_from).pack(side="left")
        self.ins_avoid, self.ins_smin = self._avoid_row(pl, 6)
        self.ins_fmax = entry_row(pl, 8, "Wall-guided: max contact force (N)", ("",),
                                  width=7)
        self.ins_mode_text = tk.StringVar(value="Mode: contact-free (keep the safety margin)")
        ttk.Label(pl, textvariable=self.ins_mode_text, foreground="#0d47a1").grid(
            row=9, column=0, columnspan=4, sticky="w", pady=(4, 0))
        bf = ttk.Frame(pl)
        bf.grid(row=10, column=0, columnspan=4, pady=(6, 0))
        for k, (txt, cmd) in enumerate((("Plan", self.ins_plan), ("Stop", self.ins_stop),
                                        ("Replay", self.ins_replay),
                                        ("Joint plot", self.ins_joint_plot),
                                        ("Export motor CSV", self.ins_export),
                                        ("Clear", self.ins_clear))):
            ttk.Button(bf, text=txt, command=cmd).grid(row=k // 3, column=k % 3, padx=2,
                                                       pady=1, sticky="ew")

        ft = ttk.LabelFrame(box, text="Follow-the-leader check of the tube design",
                            padding=6)
        ft.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self.ins_ext = entry_row(ft, 0, "Extension per tube 1/2/3 (mm)",
                                 tuple(round(v * MM, 1) for v in self.model.Lc), width=6)
        ttk.Button(ft, text="Compare deployment strategies",
                   command=self.ins_ftl_compare).grid(row=1, column=0, columnspan=4,
                                                      pady=(4, 0))
        self.ins_result = tk.StringVar()
        ttk.Label(box, textvariable=self.ins_result, font=("Consolas", 9),
                  justify="left").grid(row=3, column=0, columnspan=4, sticky="w",
                                       pady=(6, 0))
        # restore the last channel
        ch_ = None
        if os.path.exists(CHANNEL_FILE):
            try:
                ch_ = ctr_insert.Channel.load(CHANNEL_FILE)
            except (OSError, ValueError, KeyError, TypeError):
                ch_ = None
        if ch_ is None:
            self.ins_load_preset(apply=False)
        else:
            self.ins_smooth.set(ch_.smooth)
            self._ins_fill_text(ch_.waypoints * MM)
            self._ins_set_channel(ch_)

    # ---- channel ----
    def _ins_fill_text(self, W_mm):
        self.ins_text.delete("1.0", "end")
        self.ins_text.insert("end", "\n".join(
            "  ".join(f"{v:8.2f}" for v in row) for row in np.asarray(W_mm)))

    def _ins_parse(self, text):
        """Rows x y z [r] in mm (comma / semicolon / tab / space); other lines skipped."""
        r_def = float(self.ins_radius.get())
        rows = []
        for line in text.splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = [p for p in re.split(r"[,;\s]+", line) if p]
            try:
                vals = [float(p) for p in parts[:4]]
            except ValueError:
                continue                       # header line
            if len(vals) == 3:
                vals.append(r_def)
            if len(vals) == 4:
                rows.append(vals)
        if len(rows) < 2:
            raise ValueError("Enter at least 2 waypoints (x y z r in mm).")
        return np.array(rows)

    def _ins_set_channel(self, ch):
        self.channel = ch
        self._chan_wall = ch.wall_lines() * MM if ch is not None else None
        if ch is not None:
            self.ins_depth[0].set(f"{ch.length * MM:.1f}")
        self._ins_update_wall()
        if getattr(self, "canvas", None) is not None:
            self.redraw()

    def _ins_update_wall(self):
        """(Re)build the model with the rigid channel wall, or drop it."""
        rigid = getattr(self, "ins_rigid", None)
        if rigid is None or not rigid.get() or self.channel is None:
            self.model_wall = None
            return
        try:
            l0 = float(self.ins_l0.get()) / MM
            if l0 <= 0:
                raise ValueError
        except ValueError:
            self.ins_l0.set("10")
            l0 = 10.0 / MM
        mw = self.model.clone()
        mw.wall = Wall(self.channel.C, self.channel.r, contact_len=l0)
        self.model_wall = mw

    def _ins_rigid_changed(self):
        self._ins_update_wall()
        self.ins_mode_text.set(self._ins_mode_label())
        self.redraw()
        self.status.set("Rigid wall ON: the robot is guided by the channel wall (contact "
                        "model)." if self.model_wall is not None else
                        "Rigid wall OFF: contact-free model and planning.")

    def _ins_mode_label(self):
        return ("Mode: WALL-GUIDED (rigid wall, contact allowed)"
                if getattr(self, "ins_rigid", None) is not None and self.ins_rigid.get()
                else "Mode: contact-free (keep the safety margin)")

    def _disp_model(self):
        """The model the views use: with the rigid wall in wall-guided mode."""
        return self.model_wall if self.model_wall is not None else self.model

    def ins_load_preset(self, apply=True):
        if self.ins_preset.get() == ctr_insert.DEMO_PRESET:
            self.ins_radius.set(f"{ctr_insert.DEMO_RADIUS_MM:g}")   # verified radius
        try:
            ch = ctr_insert.preset_channel(self.ins_preset.get(), float(self.ins_radius.get()))
        except ValueError as e:
            messagebox.showerror("Channel", str(e))
            return
        self.ins_smooth.set(True)
        self._ins_fill_text(ch.waypoints * MM)
        if apply:
            self.ins_apply_channel()
        else:
            self._ins_set_channel(ch)

    def ins_apply_channel(self):
        try:
            W = self._ins_parse(self.ins_text.get("1.0", "end"))
            ch = ctr_insert.Channel(W / MM, smooth=self.ins_smooth.get())
        except ValueError as e:
            messagebox.showerror("Channel", str(e))
            return
        if self._wp_sel is not None and self._wp_sel >= len(ch.waypoints):
            self._wp_sel = None
        self._zoom2d = {}
        try:
            ch.save(CHANNEL_FILE)
        except OSError:
            pass
        self._ins_set_channel(ch)
        if np.linalg.norm(ch.C[0]) > 1.0e-3:
            self.status.set("Channel applied. Note: the entrance (first waypoint) is not at "
                            "the base origin.")
        else:
            self.status.set(f"Channel applied: length {ch.length * MM:.1f} mm, "
                            f"{len(ch.waypoints)} waypoints (saved to data/channel.json).")

    def ins_import_csv(self):
        path = filedialog.askopenfilename(title="Import channel waypoints",
                                          initialdir=DATA_DIR,
                                          filetypes=[("CSV / text", "*.csv *.txt"),
                                                     ("JSON", "*.json"), ("All", "*.*")])
        if not path:
            return
        try:
            if path.lower().endswith(".json"):
                ch = ctr_insert.Channel.load(path)
                self.ins_smooth.set(ch.smooth)
                W = ch.waypoints * MM
            else:
                with open(path, encoding="utf-8-sig") as f:
                    W = self._ins_parse(f.read())
        except (OSError, ValueError, KeyError, TypeError) as e:
            messagebox.showerror("Import", str(e))
            return
        self._ins_fill_text(W)
        self.ins_apply_channel()

    def ins_save_channel(self):
        if self.channel is None:
            messagebox.showinfo("Save", "Apply a channel first.")
            return
        path = filedialog.asksaveasfilename(title="Save channel", initialdir=DATA_DIR,
                                            initialfile="channel.csv",
                                            defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv"), ("JSON", "*.json")])
        if not path:
            return
        try:
            if path.lower().endswith(".json"):
                self.channel.save(path)
            else:
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write("x_mm,y_mm,z_mm,r_mm\n")
                    for row in self.channel.waypoints * MM:
                        f.write(",".join(f"{v:.4f}" for v in row) + "\n")
        except OSError as e:
            messagebox.showerror("Save", str(e))
            return
        self.status.set(f"Channel saved to {path}.")

    def ins_hide_channel(self):
        self._ins_set_channel(None)
        self.status.set("Channel hidden (Apply shows it again).")

    # ---- waypoint editing with the mouse ----
    def _ins_current_W(self):
        """Waypoints (N,4) mm as currently shown in the text box (else the channel's)."""
        try:
            return self._ins_parse(self.ins_text.get("1.0", "end"))
        except ValueError:
            if self.channel is not None:
                return self.channel.waypoints * MM
            raise

    def _ins_commit(self, W, select=None, msg=None):
        """Use the edited waypoints: rebuild + save the channel, update text and plot."""
        W = np.asarray(W, float)
        try:
            ch = ctr_insert.Channel(W / MM, smooth=self.ins_smooth.get())
        except ValueError as e:
            self.status.set(f"Waypoints not changed: {e}")
            return False
        try:
            old = self._ins_current_W()
            self._wp_undo.append(old)
            del self._wp_undo[:-50]
        except ValueError:
            pass
        self._wp_sel = select
        self._ins_fill_text(W)
        try:
            ch.save(CHANNEL_FILE)
        except OSError:
            pass
        self._ins_set_channel(ch)
        self._ins_highlight_text()
        if msg:
            self.status.set(msg)
        return True

    def _ins_highlight_text(self):
        t = self.ins_text
        t.tag_remove("wpsel", "1.0", "end")
        k = self._wp_sel
        if k is not None:
            t.tag_add("wpsel", f"{k + 1}.0", f"{k + 1}.end")
            t.see(f"{k + 1}.0")

    def ins_undo(self):
        if not self._wp_undo:
            self.status.set("Nothing to undo.")
            return
        W = self._wp_undo.pop()
        try:
            ch = ctr_insert.Channel(W / MM, smooth=self.ins_smooth.get())
        except ValueError:
            return
        self._wp_sel = None
        self._ins_fill_text(W)
        try:
            ch.save(CHANNEL_FILE)
        except OSError:
            pass
        self._ins_set_channel(ch)
        self.status.set("Waypoint edit undone.")

    def ins_delete_selected(self):
        if self._wp_sel is None:
            self.status.set("Select a waypoint first (click it in the 2D or 3D view).")
            return
        self._ins_delete(self._wp_sel)

    def _ins_delete(self, k):
        try:
            W = self._ins_current_W()
        except ValueError:
            return
        if len(W) <= 2:
            self.status.set("A channel needs at least 2 waypoints.")
            return
        if not 0 <= k < len(W):
            return
        self._ins_commit(np.delete(W, k, axis=0), None,
                         f"Waypoint {k + 1} deleted ({len(W) - 1} left).")

    def _ins_add_2d(self, i, j, a, b):
        """Add a waypoint clicked at (a, b) in the view with axes (i, j): it goes into
        the nearest segment (in that view); the hidden coordinate and the radius are
        interpolated there.  Beyond the first / last waypoint it extends the channel."""
        W = self._ins_current_W()
        P = W[:, [i, j]]
        X = np.array([a, b])
        best = None
        for s_ in range(len(W) - 1):
            d = P[s_ + 1] - P[s_]
            L2 = float(d @ d)
            t = float((X - P[s_]) @ d / L2) if L2 > 1e-12 else 0.0
            dist = np.linalg.norm(P[s_] + np.clip(t, 0, 1) * d - X)
            if best is None or dist < best[0]:
                best = (dist, s_, t)
        _, s_, t = best
        if s_ == len(W) - 2 and t > 1.0:
            new, at = W[-1].copy(), len(W)               # extend beyond the exit
        elif s_ == 0 and t < 0.0:
            new, at = W[0].copy(), 0                     # new entrance
        else:
            tc = float(np.clip(t, 0.0, 1.0))
            new, at = W[s_] + tc * (W[s_ + 1] - W[s_]), s_ + 1
        new[i], new[j] = a, b
        self._ins_commit(np.insert(W, at, new, axis=0), at,
                         f"Waypoint {at + 1} added at ({new[0]:.1f}, {new[1]:.1f}, "
                         f"{new[2]:.1f}) mm, r = {new[3]:.1f} mm.")

    def _wp_hit(self, ax, i, j, event, tol=9.0):
        """Index of the waypoint under the mouse in a 2D view (None if none)."""
        if self.channel is None:
            return None
        W = self.channel.waypoints * MM
        xy = ax.transData.transform(W[:, [i, j]])
        d = np.hypot(xy[:, 0] - event.x, xy[:, 1] - event.y)
        k = int(np.argmin(d))
        return k if d[k] <= tol else None

    def _on_2d_press(self, event):
        if not (self.ins_edit.get() and self.channel is not None):
            return
        hit = next(((ax, i, j) for ax, i, j in self._ax2d if ax is event.inaxes), None)
        if hit is None or event.xdata is None:
            return
        ax, i, j = hit
        k = self._wp_hit(ax, i, j, event)
        if event.button == 3:                            # right click: delete
            if k is not None:
                self._ins_delete(k)
            return
        if event.button != 1:
            return
        if k is None:
            self._ins_add_2d(i, j, event.xdata, event.ydata)
            return
        self._wp_sel = k                                 # select, maybe drag
        self._ins_highlight_text()
        line, = ax.plot([event.xdata], [event.ydata], "o", ms=10, mfc="none",
                        mec="#d6336c", mew=2)
        self._wp_drag = {"k": k, "i": i, "j": j, "ax": ax, "line": line,
                         "x0": event.x, "y0": event.y, "pos": (event.xdata, event.ydata)}
        self.canvas2d.draw_idle()

    def _on_2d_motion(self, event):
        d = self._wp_drag
        if d is None or event.inaxes is not d["ax"] or event.xdata is None:
            return
        d["pos"] = (event.xdata, event.ydata)
        d["line"].set_data([event.xdata], [event.ydata])
        self.canvas2d.draw_idle()
        self.status.set(f"Moving waypoint {d['k'] + 1}: "
                        f"{'xyz'[d['i']]} = {event.xdata:.1f}, "
                        f"{'xyz'[d['j']]} = {event.ydata:.1f} mm")

    def _on_2d_release(self, event):
        d, self._wp_drag = self._wp_drag, None
        if d is None:
            return
        moved = math.hypot(event.x - d["x0"], event.y - d["y0"]) > 3
        if not moved:
            self.status.set(f"Waypoint {d['k'] + 1} selected (drag = move, right click "
                            f"or Delete selected = remove).")
            self.redraw()
            return
        try:
            W = self._ins_current_W()
        except ValueError:
            return
        k = d["k"]
        if k < len(W):
            W[k, d["i"]], W[k, d["j"]] = d["pos"]
            self._ins_commit(W, k, f"Waypoint {k + 1} moved to ({W[k, 0]:.1f}, "
                                   f"{W[k, 1]:.1f}, {W[k, 2]:.1f}) mm.")

    def _on_2d_scroll(self, event):
        """Waypoint editing: mouse wheel zooms a 2D view about the mouse position."""
        if not (self.ins_edit.get() and self.channel is not None):
            return
        hit = next(((ax, i, j) for ax, i, j in self._ax2d if ax is event.inaxes), None)
        if hit is None or event.xdata is None:
            return
        ax, i, j = hit
        f = 0.8 if event.button == "up" else 1.25
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        cx, cy = event.xdata, event.ydata
        xl = (cx - (cx - x0) * f, cx + (x1 - cx) * f)
        yl = (cy - (cy - y0) * f, cy + (y1 - cy) * f)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        self._zoom2d[(i, j)] = (xl, yl)
        self.canvas2d.draw_idle()

    def _on_2d_key(self, event):
        if event.key in ("delete", "backspace") and self.ins_edit.get():
            self.ins_delete_selected()

    def _on_3d_pick(self, event):
        """3D view: left click = select a waypoint, right click = delete it."""
        if event.artist is not self.art.get("waypoints") or not len(event.ind):
            return
        if not self.ins_edit.get():
            return
        k = int(event.ind[0])
        if event.mouseevent.button == 3:
            self._ins_delete(k)
        else:
            self._wp_sel = k
            self._ins_highlight_text()
            self.status.set(f"Waypoint {k + 1} selected.")
            self.redraw()

    def _ins_toggle_edit(self):
        if self.ins_edit.get():
            if self.channel is None:
                self.ins_apply_channel()
            self.plot_tabs.select(self.tab2d)
            self.status.set("Waypoint editing: 2D views - left click = add, drag = move, "
                            "right click = delete.  3D view - click = select, right click "
                            "= delete.")
        else:
            self._wp_sel = None
            self._ins_highlight_text()
        self._zoom2d = {}
        self.redraw()

    # ---- planner ----
    def _ins_options(self):
        contact = self.model_wall is not None
        fm = self.ins_fmax[0].get().strip()
        o = ctr_insert.InsertOptions(
            margin=float(self.ins_margin[0].get()) / MM,
            w_center=0.0 if contact else max(0.0, float(self.ins_wc[0].get())),
            w_ftl=max(0.0, float(self.ins_wf[0].get())),
            min_stability=None if contact else self._min_stab(self.ins_avoid,
                                                              self.ins_smin),
            contact=contact,
            contact_len=(self.model_wall.wall.contact_len if contact else 10e-3),
            max_force=(float(fm) if (contact and fm) else None))
        return o

    def ins_plan(self):
        if self.channel is None:
            messagebox.showinfo("Insertion", "Apply a channel first.")
            return
        if self._ins_job is not None:
            messagebox.showinfo("Insertion", "Planning is already running (Stop first).")
            return
        try:
            opt = self._ins_options()
            depth = float(self.ins_depth[0].get()) / MM
            n = int(float(self.ins_steps[0].get()))
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Please check the planner fields.")
            return
        self.stop_traj()
        model, ch = self.model.clone(), self.channel
        q0 = (ctr_insert.retracted(model, self.q[model.n:])
              if self.ins_from.get() == "retracted" else self.q.copy())
        planner = ctr_insert.InsertionPlanner(model, ch, opt)
        self.ins_results, self.ins_q0 = [], q0
        self.q = q0
        self.path = None
        self.target = self.target_dir = None
        self.traj_dirs = None
        self.traced = [model.forward(q0).tip_pos]
        self._set_sliders(self.q)
        self.redraw()
        stop = self._ins_stop_ev = threading.Event()
        box, prog = {}, {"ver": 0, "poses": []}
        t0 = time.perf_counter()
        tip0 = self.traced[0]
        seen = {"ver": 0}

        def on_step(k, n_t, poses):
            # the list can get shorter after a backtrack: hand over a new list
            prog["k"], prog["n"], prog["poses"] = k + 1, n_t, poses
            prog["ver"] += 1

        def work():
            try:
                planner.run(q0, depth, n, stop=stop, on_step=on_step)
            except Exception as e:   # reported in the GUI thread
                box["error"] = e

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def poll():
            ver = prog["ver"]
            if ver != seen["ver"]:
                seen["ver"] = ver
                poses = prog["poses"]
                self.ins_results = list(poses)
                self.traced = [tip0] + [r.state.tip_pos for r in poses]
                if poses:
                    r = poses[-1]
                    self.q = _wrap(r.q, model.n)
                    self._set_sliders(self.q)
                    self.status.set(f"Insertion: target {prog.get('k', 0)}/{prog.get('n', 0)}"
                                    f"  depth {r.state.s[-1] * MM:.1f} mm  "
                                    f"clearance {r.min_clear * MM:.2f} mm  "
                                    f"FTL {r.ftl_dev * MM:.2f} mm")
                self.redraw()
            if th.is_alive() or ver != prog["ver"]:
                self._ins_job = self.root.after(60, poll)
                return
            self._ins_job = None
            self._ins_summary(time.perf_counter() - t0)
            if "error" in box:
                messagebox.showerror("Insertion", str(box["error"]))

        self._ins_job = self.root.after(60, poll)

    def _ins_summary(self, dt=None):
        R = self.ins_results
        if not R:
            self.ins_result.set("")
            return
        ok = sum(r.success for r in R)
        clr = np.array([r.min_clear for r in R]) * MM
        mv = np.array([r.info.get("move_clear", np.inf) for r in R]) * MM
        dev = np.array([r.ftl_dev for r in R]) * MM
        err = np.array([r.tip_error for r in R]) * MM
        S = np.array([r.state.stability for r in R])
        Q = np.array([self.ins_q0] + [r.q for r in R])
        dQ = np.abs(np.diff(Q, axis=0))
        contact = "contact_force" in R[-1].info
        Fc = np.array([r.info.get("contact_force", 0.0) for r in R])
        Fm = np.array([r.info.get("move_force", 0.0) for r in R])
        pen = np.array([r.info.get("max_pen", 0.0) for r in R]) * MM
        lat = np.array([r.info.get("lateral", 0.0) for r in R]) * MM
        last = R[-1]
        msg = ""
        if last.info.get("stalled"):
            msg += (f"STALLED at depth {last.state.s[-1] * MM:.1f} mm: the tubes cannot\n"
                    f"follow the channel further (wall / tip target).\n")
        msg += (f"Poses          : {len(R)}  (ok {ok}, failed {len(R) - ok})\n"
                f"Depth reached  : {R[-1].state.s[-1] * MM:.1f} mm "
                f"(tip on target {np.sum(err < 0.5):d}/{len(R)})\n"
                f"Tip error      : max {err.max():.3f} mm\n"
                + (f"Min clearance  : {np.min(clr):.2f} mm at poses, "
                   f"{np.min(mv):.2f} mm during moves\n"
                   f"Wall contact   : {int(np.sum((clr < 0) | (mv < 0)))} poses / moves\n"
                   if not contact else
                   f"Mode           : WALL-GUIDED (rigid wall)\n"
                   f"Contact force  : max {np.max(Fc):.2f} N at poses, "
                   f"{np.max(Fm):.2f} N during moves\n"
                   f"In contact     : {int(np.sum(Fc > 1e-6))}/{len(R)} poses, "
                   f"max penetration {max(0.0, np.max(pen)):.2f} mm (model)\n"
                   f"Tip off centre : max {np.max(lat):.2f} mm\n")
                + f"FTL deviation  : max {dev.max():.2f} mm, mean {dev.mean():.2f} mm\n"
                f"Max joint step : {dQ[:, :3].max() * MM:.1f} mm, "
                f"{math.degrees(dQ[:, 3:].max()):.1f} deg"
                + ("" if contact else f"\nMin stability S: {np.nanmin(S):.3f}"))
        if dt is not None:
            msg += f"\nTime           : {dt:.1f} s"
        self.ins_result.set(msg)
        self.status.set("Insertion planning finished." if not last.info.get("stalled")
                        else "Insertion stalled: see the Insertion tab.")

    def ins_stop(self):
        if getattr(self, "_ins_stop_ev", None) is not None:
            self._ins_stop_ev.set()

    def ins_replay(self):
        if not self.ins_results:
            messagebox.showinfo("Replay", "Plan an insertion first.")
            return
        if self._ins_job is not None:
            return
        self.stop_traj()
        self.path = self.traj_dirs = None
        self.traced = []
        poses = [self.ins_q0] + [r.q for r in self.ins_results]

        def step(k):
            if k >= len(poses):
                self._ins_job = None
                self.status.set("Replay finished.")
                return
            self.q = _wrap(poses[k], self.model.n)
            self.traced.append(self._disp_model().forward(self.q).tip_pos)
            self._set_sliders(self.q)
            self.redraw()
            self._ins_job = self.root.after(60, step, k + 1)

        step(0)

    def ins_joint_plot(self):
        R = self.ins_results
        if not R:
            messagebox.showinfo("Joint plot", "Plan an insertion first.")
            return
        Q = np.array([r.q for r in R])
        k = np.arange(1, len(R) + 1)
        win = tk.Toplevel(self.root)
        win.title("Insertion - joints, clearance, follow-the-leader")
        fig = Figure(figsize=(7, 8.5))
        a1, a2, a3, a4 = (fig.add_subplot(411 + i) for i in range(4))
        for i in range(3):
            a1.plot(k, Q[:, i] * MM, color=COLORS[i], label=f"Translation {i + 1}")
            a2.plot(k, np.degrees(np.unwrap(Q[:, 3 + i])), color=COLORS[i],
                    label=f"Rotation {i + 1}")
        clr = np.array([r.min_clear for r in R]) * MM
        mv = np.array([r.info.get("move_clear", np.nan) for r in R]) * MM
        if "contact_force" in R[-1].info:          # wall-guided
            a3.plot(k, [r.info.get("contact_force", 0.0) for r in R], "b.-",
                    label="contact force at pose (N)")
            a3.plot(k, [r.info.get("move_force", 0.0) for r in R], "c.",
                    label="max during move (N)")
            a3.set_ylabel("contact force (N)")
        else:
            a3.plot(k, clr, "b.-", label="min clearance at pose")
            a3.plot(k, np.where(np.isfinite(mv), mv, np.nan), "c.", label="min during move")
            a3.axhline(0, color="r", ls="--", lw=0.8, label="wall")
            a3.axhline(float(self.ins_margin[0].get()), color="orange", ls=":", lw=0.8,
                       label="margin")
            a3.set_ylabel("clearance (mm)")
        a4.plot(k, [r.ftl_dev * MM for r in R], "m.-", label="FTL deviation")
        a4.plot(k, [r.tip_error * MM for r in R], "k.-", label="tip error")
        a1.set_ylabel("mm")
        a2.set_ylabel("deg")
        a4.set_ylabel("mm")
        a4.set_xlabel("pose")
        for a in (a1, a2, a3, a4):
            a.grid(alpha=0.3)
            a.legend(fontsize=7, loc="best")
        fig.tight_layout()
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)

    def ins_export(self):
        """Motor sequence CSV (motor window -> Multi-point sequence -> Load CSV): the
        start pose and every planned pose, plus clearance / FTL columns for reference."""
        R = self.ins_results
        if not R:
            messagebox.showinfo("Export", "Plan an insertion first.")
            return
        if self._ins_job is not None:
            messagebox.showinfo("Export", "Wait until planning / replay has finished.")
            return
        n_fail = sum(not r.success for r in R)
        if n_fail and not messagebox.askokcancel(
                "Export", f"{n_fail} of {len(R)} poses failed (wall contact or tip off the "
                          f"channel).\nExport anyway?"):
            return
        path = filedialog.asksaveasfilename(
            title="Export motor sequence", initialdir=DATA_DIR,
            initialfile="insertion_motor.csv", defaultextension=".csv",
            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        st0 = self.model.forward(self.ins_q0)
        Q = np.array([self.ins_q0] + [r.q for r in R])
        lin = Q[:, :3] * MM
        rot = np.degrees(np.unwrap(Q[:, 3:], axis=0))
        head = ["beta1_mm", "beta2_mm", "beta3_mm", "alpha1_deg", "alpha2_deg", "alpha3_deg",
                "speed_pct", "dwell_s", "target_x_mm", "target_y_mm", "target_z_mm",
                "tip_x_mm", "tip_y_mm", "tip_z_mm", "tip_error_mm", "min_clear_mm",
                "move_clear_mm", "ftl_dev_mm", "S", "ok", "contact_force_N"]
        rows = [(st0.tip_pos, st0.tip_pos, 0.0, np.nan, np.nan, 0.0,
                 st0.stability, True)]
        rows += [(r.target, r.state.tip_pos, r.tip_error, r.min_clear,
                  r.info.get("move_clear", np.nan), r.ftl_dev, r.state.stability, r.success)
                 for r in R]
        forces = [0.0] + [r.info.get("contact_force", 0.0) for r in R]
        try:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(",".join(head) + "\n")
                for k, (tg, tp, e, c, mc, dv, S, ok) in enumerate(rows):
                    vals = ([f"{v:.4f}" for v in lin[k]] + [f"{v:.4f}" for v in rot[k]]
                            + ["", "0"] + [f"{v * MM:.4f}" for v in tg]
                            + [f"{v * MM:.4f}" for v in tp]
                            + [f"{e * MM:.4f}",
                               "" if not np.isfinite(c) else f"{c * MM:.4f}",
                               "" if not np.isfinite(mc) else f"{mc * MM:.4f}",
                               f"{dv * MM:.4f}", f"{S:.4f}", "1" if ok else "0",
                               f"{forces[k]:.4f}"])
                    f.write(",".join(vals) + "\n")
        except OSError as e:
            messagebox.showerror("Export", str(e))
            return
        self.status.set(f"{len(rows)} poses exported to {path} "
                        f"(motor window -> Multi-point sequence -> Load CSV).")

    def ins_clear(self):
        self.ins_stop()
        if self._ins_job is not None:
            self.root.after_cancel(self._ins_job)
            self._ins_job = None
        self.ins_results = []
        self.traced = []
        self.ins_result.set("")
        self.redraw()

    def ins_ftl_compare(self):
        """Run the three deployment strategies to the same final pose and plot the
        follow-the-leader deviation (and the clearance in the channel) vs. depth."""
        try:
            ext = np.array(read_floats(self.ins_ext)) / MM
        except ValueError:
            messagebox.showerror("Invalid input", "Extensions must be numbers.")
            return
        model = self.model.clone()
        self._busy("Comparing deployment strategies ...")
        try:
            prof = {s: ctr_insert.ftl_profile(
                model, ctr_insert.deployment_schedule(model, s, ext, self.q[model.n:], 120),
                self.channel) for s in ctr_insert.DEPLOY_STRATEGIES}
        finally:
            self._busy(None)
        win = tk.Toplevel(self.root)
        win.title("Follow-the-leader: deployment strategies")
        rows = 2 if self.channel is not None else 1
        fig = Figure(figsize=(7, 3.4 * rows + 0.6))
        a1 = fig.add_subplot(rows, 1, 1)
        a2 = fig.add_subplot(rows, 1, 2) if rows == 2 else None
        lines = []
        for s, p in prof.items():
            a1.plot(p["depth"] * MM, p["dev"] * MM, label=s)
            if a2 is not None:
                a2.plot(p["depth"] * MM, p["clear"] * MM, label=s)
            line = f"{s:30s} max FTL dev {p['dev'].max() * MM:6.2f} mm"
            if p["clear"] is not None:
                line += f",  min clearance {p['clear'].min() * MM:6.2f} mm"
            lines.append(line)
        a1.set_ylabel("FTL deviation (mm)")
        a1.set_title("Rotations = current pose; same final pose for every strategy",
                     fontsize=9)
        if a2 is not None:
            a2.axhline(0, color="r", ls="--", lw=0.8)
            a2.set_ylabel("min clearance (mm)")
        (a2 or a1).set_xlabel("tip depth = arc length of the inner tube end (mm)")
        for a in (a1, a2):
            if a is not None:
                a.grid(alpha=0.3)
                a.legend(fontsize=7)
        fig.tight_layout()
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)
        self.ins_result.set("\n".join(lines) + "\n0 mm = perfect follow-the-leader.")

    # ======================= workspace =======================
    WS_COLOR_MODES = ("Height z", "Distance from z-axis", "Tip angle from +z",
                      "Stability S")

    def _build_ws_tab(self):
        box = self._tab(" Workspace ")
        self.ws_n = entry_row(box, 0, "Number of samples", (3000,))
        ttk.Label(box, text="Joints to vary").grid(row=1, column=0, sticky="w", pady=2)
        self.ws_mode = tk.StringVar(value="All 6 joints")
        ttk.Combobox(box, textvariable=self.ws_mode, state="readonly", width=24,
                     values=("All 6 joints", "Translations only (current rotations)")
                     ).grid(row=1, column=1, columnspan=3, sticky="w", padx=2)
        ttk.Label(box, text="Color by").grid(row=2, column=0, sticky="w", pady=2)
        self.ws_color = tk.StringVar(value=self.WS_COLOR_MODES[0])
        cb = ttk.Combobox(box, textvariable=self.ws_color, state="readonly", width=24,
                          values=self.WS_COLOR_MODES)
        cb.grid(row=2, column=1, columnspan=3, sticky="w", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda _: self._recolor_ws())
        ttk.Label(box, text="Random joint values within the joint limits; each dot is\n"
                            "one reachable tip position; the colour bar beside the\n"
                            "3D view shows the value of each colour.\n"
                            "Stability S: red = unstable / near snap, green = safe.",
                  foreground=GRAY, justify="left").grid(row=3, column=0, columnspan=4,
                                                        sticky="w", pady=(6, 0))
        btns = ttk.Frame(box)
        btns.grid(row=4, column=0, columnspan=4, pady=(10, 0))
        ttk.Button(btns, text="Compute", command=self.compute_ws).grid(row=0, column=0,
                                                                        padx=3, pady=2)
        ttk.Button(btns, text="Stop", command=self._cancel_ws).grid(row=0, column=1,
                                                                     padx=3, pady=2)
        ttk.Button(btns, text="Clear", command=self.clear_ws).grid(row=0, column=2,
                                                                    padx=3, pady=2)
        ttk.Button(btns, text="2D views", command=self.ws_2d_views).grid(row=0, column=3,
                                                                          padx=3, pady=2)
        self.ws_info = tk.StringVar()
        ttk.Label(box, textvariable=self.ws_info, font=("Consolas", 9),
                  justify="left").grid(row=5, column=0, columnspan=4, sticky="w",
                                       pady=(10, 0))

    def _ws_values(self):
        mode = self.ws_color.get()
        if mode == "Distance from z-axis":
            return np.hypot(self.ws_pts[:, 0], self.ws_pts[:, 1])
        if mode == "Tip angle from +z":
            return self.ws_theta
        if mode == "Stability S":
            return self.ws_S
        return self.ws_pts[:, 2]

    def _ws_cmap(self):
        """(cmap, vmin, vmax) for the current colour mode."""
        if self.ws_color.get() == "Stability S":
            return "RdYlGn", 0.0, 4 * STABILITY_WARN
        return "viridis", None, None

    def _ws_label(self):
        mode = self.ws_color.get()
        return mode + (" (deg)" if "angle" in mode else "" if "Stability" in mode else " (mm)")

    def _ws_colorbar(self, fig, mappable, **kw):
        """Colour bar with the value scale of the current mode (S: near-snap limit marked)."""
        cb = fig.colorbar(mappable, label=self._ws_label(), **kw)
        if self.ws_color.get() == "Stability S":
            cb.add_lines([STABILITY_WARN], ["black"], [2.0])
            cb.set_label(f"Stability S  (line = near-snap limit {STABILITY_WARN:g})")
        return cb

    def compute_ws(self):
        try:
            n = int(float(self.ws_n[0].get()))
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Number of samples must be a positive integer.")
            return
        self._cancel_ws()
        self.stop_traj()
        q_now = self.q.copy()
        only_trans = self.ws_mode.get().startswith("Translations")
        model = self.model.clone()
        seed = int(time.time() * 1e3) % (2 ** 31)
        pts, theta, stab = [], [], []      # list.append is thread-safe
        stop = self._ws_stop = threading.Event()
        box = {"done": 0}
        t0 = time.perf_counter()

        def on_part(P, T, S):
            pts.extend(P)
            theta.extend(T)
            stab.extend(S)

        def work():
            # all CPU cores (core.parallel); the GUI thread only draws
            try:
                ctr_datagen.workspace(model, n, seed,
                                      q_fixed_alpha=q_now[model.n:] if only_trans else None,
                                      on_part=on_part, stop=stop.is_set)
            except Exception as e:      # reported in the GUI thread
                box["error"] = e

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def poll():
            alive = th.is_alive()       # read first: no part can be missed at the end
            k = len(stab)
            if k != box["done"]:
                box["done"] = k
                self.ws_pts, self.ws_theta, self.ws_S = (np.array(pts[:k]),
                                                         np.array(theta[:k]),
                                                         np.array(stab[:k]))
                self._draw_ws()
            if alive:
                self.status.set(f"Workspace on {ctr_parallel.workers()} CPU processes: "
                                f"{k} points ({time.perf_counter() - t0:.0f} s)")
                self._ws_job = self.root.after(400, poll)
                return
            self._ws_job = None
            if "error" in box:
                messagebox.showerror("Workspace", str(box["error"]))
                self.status.set("Workspace failed.")
            elif stop.is_set():
                self.status.set("Workspace stopped.")
            else:
                self._ws_summary(n, time.perf_counter() - t0)

        self.ws_info.set("Computing ...")
        self._ws_job = self.root.after(400, poll)

    def _ws_summary(self, n, dt):
        P = self.ws_pts
        if P is None or len(P) == 0:
            self.ws_info.set("No valid samples.")
            return
        r = np.hypot(P[:, 0], P[:, 1])
        self.ws_info.set(
            f"Valid samples  : {len(P)}/{n}  ({dt:.1f} s)\n"
            f"x range        : {P[:, 0].min():8.1f} .. {P[:, 0].max():8.1f} mm\n"
            f"y range        : {P[:, 1].min():8.1f} .. {P[:, 1].max():8.1f} mm\n"
            f"z range        : {P[:, 2].min():8.1f} .. {P[:, 2].max():8.1f} mm\n"
            f"Max radius     : {r.max():8.1f} mm (from z-axis)\n"
            f"Tip angle      : {self.ws_theta.min():5.1f} .. {self.ws_theta.max():5.1f} deg\n"
            f"Near snap      : {np.mean(self.ws_S < STABILITY_WARN) * 100:5.1f} % of samples "
            f"(S < {STABILITY_WARN:g})")
        self.status.set("Workspace finished.")

    def _cancel_ws(self):
        if getattr(self, "_ws_stop", None) is not None:
            self._ws_stop.set()
        if self._ws_job is not None:
            self.root.after_cancel(self._ws_job)
            self._ws_job = None
            self.status.set("Workspace stopped.")

    def _draw_ws(self):
        if self.ws_scatter is not None:
            self.ws_scatter.remove()
            self.ws_scatter = None
        if self.ws_pts is not None and len(self.ws_pts):
            P = self.ws_pts
            cmap, vmin, vmax = self._ws_cmap()
            self.ws_scatter = self.ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=self._ws_values(),
                                              cmap=cmap, vmin=vmin, vmax=vmax, s=3,
                                              alpha=0.5, depthshade=False, zorder=1)
        cax = self.ws_cax
        cax.cla()
        # make room on the right for the colour bar (3D axes default: [0.125, 0.11, 0.775, 0.77])
        self.ax.set_position([0.04 if self.ws_scatter is not None else 0.125, 0.11, 0.775, 0.77])
        if self.ws_scatter is not None:
            cax.set_visible(True)
            cb = self._ws_colorbar(self.fig, self.ws_scatter, cax=cax)
            cb.solids.set_alpha(1.0)          # bar opaque even though the dots are not
            cb.ax.tick_params(labelsize=8)
        else:
            cax.set_visible(False)
        self.canvas.draw_idle()

    def _recolor_ws(self):
        if self.ws_pts is not None:
            self._draw_ws()

    def clear_ws(self):
        self._cancel_ws()
        self.ws_pts = self.ws_theta = self.ws_S = None
        self._draw_ws()
        self.ws_info.set("")
        self.status.set("Workspace cleared.")

    def ws_2d_views(self):
        if self.ws_pts is None or len(self.ws_pts) == 0:
            messagebox.showinfo("2D views", "Compute the workspace first.")
            return
        P, v = self.ws_pts, self._ws_values()
        win = tk.Toplevel(self.root)
        win.title("Workspace - 2D projections")
        fig = Figure(figsize=(11, 4.6))
        views = (("Side view (x-z)", 0, 2, "x (mm)", "z (mm)"),
                 ("Side view (y-z)", 1, 2, "y (mm)", "z (mm)"),
                 ("Top view (x-y)", 0, 1, "x (mm)", "y (mm)"))
        sc = None
        cmap, vmin, vmax = self._ws_cmap()
        for k, (title, i, j, xl, yl) in enumerate(views):
            a = fig.add_subplot(1, 3, k + 1)
            sc = a.scatter(P[:, i], P[:, j], c=v, cmap=cmap, vmin=vmin, vmax=vmax, s=2,
                           alpha=0.5)
            a.set_title(title, fontsize=10)
            a.set_xlabel(xl)
            a.set_ylabel(yl)
            a.set_aspect("equal", adjustable="datalim")
            a.grid(alpha=0.3)
        cb = self._ws_colorbar(fig, sc, ax=fig.axes, shrink=0.85)
        cb.solids.set_alpha(1.0)
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)

    # ======================= neural network =======================
    def _build_nn_tab(self):
        box = self._tab(" Neural ")
        d = ttk.LabelFrame(box, text=" 1. Training data (from the Cosserat model) ", padding=6)
        d.grid(row=0, column=0, sticky="ew")
        self.nn_n = entry_row(d, 0, "Samples", (50000,))
        self.nn_excl = tk.BooleanVar(value=True)
        ttk.Checkbutton(d, text=f"Exclude near-snap samples (S < {STABILITY_WARN:g})",
                        variable=self.nn_excl).grid(row=1, column=0, columnspan=4, sticky="w")
        ttk.Button(d, text="Generate data", command=self.nn_generate).grid(
            row=2, column=0, sticky="w", pady=(4, 0))
        self.nn_data_info = tk.StringVar(value="No data.")
        ttk.Label(d, textvariable=self.nn_data_info, foreground=GRAY).grid(
            row=2, column=1, columnspan=3, sticky="w", padx=6)
        io = ttk.Frame(d)
        io.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Button(io, text="Import CSV...", command=self.nn_import).pack(side="left")
        ttk.Button(io, text="Export CSV...", command=self.nn_export).pack(side="left", padx=4)
        ttk.Button(io, text="Clear data", command=self.nn_clear_data).pack(side="left")

        t = ttk.LabelFrame(box, text=" 2. Network (MLP) ", padding=6)
        t.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.nn_cfg_info = tk.StringVar()
        ttk.Label(t, textvariable=self.nn_cfg_info, foreground=GRAY, justify="left").grid(
            row=0, column=0, columnspan=3, sticky="w")
        ttk.Button(t, text="Settings...", command=self.nn_settings_dialog).grid(
            row=0, column=3, sticky="ne", padx=(6, 0))
        self._nn_cfg_refresh()
        bt = ttk.Frame(t)
        bt.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Button(bt, text="Train", command=self.nn_train).pack(side="left", padx=(0, 4))
        ttk.Button(bt, text="Stop", command=self._nn_stop.set).pack(side="left", padx=4)
        ttk.Button(bt, text="Save", command=self.nn_save).pack(side="left", padx=4)
        ttk.Button(bt, text="Load", command=self._nn_try_load).pack(side="left", padx=4)
        self.nn_fig = Figure(figsize=(3.9, 1.9), dpi=90)
        self.nn_ax = self.nn_fig.add_subplot()
        self.nn_canvas = FigureCanvasTkAgg(self.nn_fig, master=t)
        self.nn_canvas.get_tk_widget().grid(row=3, column=0, columnspan=4, pady=(4, 0))
        self._nn_plot_loss([], [])
        self.nn_train_info = tk.StringVar(value="No network.")
        ttk.Label(t, textvariable=self.nn_train_info, font=("Consolas", 9),
                  justify="left").grid(row=4, column=0, columnspan=4, sticky="w")

        c = ttk.LabelFrame(box, text=" 3. Compare with the physical model ", padding=6)
        c.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(c, text="Benchmark", command=self.nn_benchmark).grid(row=0, column=0,
                                                                         sticky="w")
        ttk.Label(c, text="Use the network in Inverse / Trajectory via 'IK solver'.",
                  foreground=GRAY).grid(row=0, column=1, sticky="w", padx=6)
        self.nn_bench_info = tk.StringVar()
        ttk.Label(c, textvariable=self.nn_bench_info, font=("Consolas", 9),
                  justify="left").grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _nn_cfg_refresh(self):
        c = self.nn_cfg
        txt = (f"MLP {c['layers']} x {c['hidden']}, {c['activation']}\n"
               f"{c['epochs']} epochs, batch {c['batch']}, lr {c['lr']:g}\n"
               f"IK: {c['n_starts']} / {c['n_starts_track']} starts, {c['ik_iters']} iterations")
        if self.nn_net is not None:
            n = self.nn_net
            txt += f"\nLoaded network: {n.layers} x {n.hidden}, {n.activation}"
        self.nn_cfg_info.set(txt)

    def nn_settings_dialog(self):
        """Edit the neural settings; saved to data/nn_settings.json."""
        if getattr(self, "_nn_dlg", None) is not None and self._nn_dlg.winfo_exists():
            self._nn_dlg.lift()
            return
        win = self._nn_dlg = tk.Toplevel(self.root)
        win.title("Neural network - settings")
        win.transient(self.root)
        win.resizable(False, False)
        vars_ = {}
        r = 0
        for group, items in NN_SETTINGS_SPEC.items():
            f = ttk.LabelFrame(win, text=f" {group} ", padding=6)
            f.grid(row=r, column=0, sticky="ew", padx=8, pady=(8 if r == 0 else 4, 0))
            r += 1
            for i, (key, label, typ, *_rest) in enumerate(items):
                ttk.Label(f, text=label).grid(row=i, column=0, sticky="w", pady=1)
                v = tk.StringVar(value=str(self.nn_cfg[key]))
                if isinstance(typ, str) and typ.startswith("choice:"):
                    w = ttk.Combobox(f, textvariable=v, state="readonly", width=10,
                                     values=typ[7:].split("|"))
                else:
                    w = ttk.Entry(f, textvariable=v, width=12, justify="right")
                w.grid(row=i, column=1, sticky="e", padx=(10, 0), pady=1)
                f.columnconfigure(0, weight=1)
                vars_[key] = v
        ttk.Label(win, text="Network size / activation take effect at the next Train.\n"
                            "IK settings take effect immediately.",
                  foreground=GRAY, justify="left").grid(row=r, column=0, sticky="w",
                                                        padx=8, pady=(6, 0))
        r += 1

        def parse():
            out = {}
            for items in NN_SETTINGS_SPEC.values():
                for key, label, typ, _d, lo, hi in items:
                    t = vars_[key].get().strip()
                    if isinstance(typ, str) and typ.startswith("choice:"):
                        out[key] = t
                        continue
                    if typ == "seed":
                        if t == "":
                            out[key] = ""
                            continue
                        typ = int
                    try:
                        val = float(t)
                        if typ is int:
                            if val != int(val):
                                raise ValueError
                            val = int(val)
                    except ValueError:
                        raise ValueError(f"{label}: not a valid "
                                         f"{'integer' if typ is int else 'number'}.") from None
                    if not lo <= val <= hi:
                        raise ValueError(f"{label}: must be between {lo:g} and {hi:g}.")
                    out[key] = val
            return out

        def apply(close):
            try:
                cfg = parse()
            except ValueError as e:
                messagebox.showerror("Settings", str(e), parent=win)
                return
            self.nn_cfg = cfg
            ctr_parallel.set_workers(cfg["cpu_workers"])
            try:
                with open(NN_SETTINGS_FILE, "w", encoding="utf-8") as fh:
                    json.dump(cfg, fh, indent=2)
            except OSError as e:
                messagebox.showerror("Settings", str(e), parent=win)
                return
            self._nn_cfg_refresh()
            self.status.set("Neural settings saved to data/nn_settings.json.")
            if close:
                win.destroy()

        def defaults():
            for k, v in vars_.items():
                v.set(str(NN_DEFAULTS[k]))

        b = ttk.Frame(win)
        b.grid(row=r, column=0, pady=8)
        ttk.Button(b, text="OK", command=lambda: apply(True)).pack(side="left", padx=3)
        ttk.Button(b, text="Apply", command=lambda: apply(False)).pack(side="left", padx=3)
        ttk.Button(b, text="Defaults", command=defaults).pack(side="left", padx=3)
        ttk.Button(b, text="Cancel", command=win.destroy).pack(side="left", padx=3)

    def _nn_plot_loss(self, tr, va):
        ax = self.nn_ax
        ax.cla()
        if tr:
            ax.semilogy(range(1, len(tr) + 1), tr, label="train")
            ax.semilogy(range(1, len(va) + 1), va, label="validation")
            ax.legend(fontsize=7)
        ax.set_xlabel("epoch", fontsize=8)
        ax.set_ylabel("loss", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        self.nn_fig.tight_layout()
        self.nn_canvas.draw_idle()

    def _nn_busy(self):
        if self._nn_thread is not None and self._nn_thread.is_alive():
            messagebox.showinfo("Neural", "Please wait - a neural task is still running.")
            return True
        return False

    def _nn_run(self, work, done, label):
        """Run work() in a background thread, poll progress, then call done(result)."""
        self._nn_stop.clear()
        self._nn_prog = {"text": label}
        box = {}

        def target():
            try:
                box["result"] = work()
            except Exception as e:  # report in the GUI thread
                box["error"] = e

        self._nn_thread = threading.Thread(target=target, daemon=True)
        self._nn_thread.start()

        def poll():
            self.status.set(self._nn_prog.get("text", label))
            if "loss" in self._nn_prog:
                tr, va = self._nn_prog["loss"]
                self._nn_plot_loss(list(tr), list(va))
            if self._nn_thread.is_alive():
                self.root.after(300, poll)
            elif "error" in box:
                messagebox.showerror("Neural", f"{label} failed:\n{box['error']}")
                self.status.set(f"{label} failed.")
            else:
                done(box.get("result"))

        poll()

    def _nn_reset(self):
        self._nn_stop.set()
        self.nn_ds = self.nn_net = self.nn_robot = self.nn_report = None
        self.nn_data_info.set("No data.")
        self.nn_train_info.set("No network.")
        self._nn_cfg_refresh()
        self.nn_bench_info.set("")
        self._nn_plot_loss([], [])

    def nn_generate(self):
        if self._nn_busy():
            return
        try:
            n = int(float(self.nn_n[0].get()))
            if n < 100:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Samples must be an integer >= 100.")
            return
        model = self.model.clone()  # own instance for the thread
        excl = self.nn_excl.get()
        t0 = time.perf_counter()

        def prog(done, total):
            dt = time.perf_counter() - t0
            eta = f", ~{dt / done * (total - done):.0f} s left" if done else ""
            self._nn_prog["text"] = (f"Generating data on {workers} CPU processes: "
                                     f"{done}/{total}  ({dt:.0f} s{eta})")

        seed = self.nn_cfg["data_seed"]
        seed = int(t0) % 10000 if seed in ("", None) else int(seed)
        workers = ctr_parallel.workers()

        def work():
            return ctr_nn.generate_dataset(model, n, exclude_snap=excl, seed=seed,
                                           workers=workers, progress=prog,
                                           stop=self._nn_stop.is_set)

        def done(ds):
            self._nn_set_data(ds, append=self._nn_ask_append("Generate data"))
            self.status.set(f"Training data ready ({time.perf_counter() - t0:.0f} s).")

        self._nn_run(work, done, "Generating data")

    def _nn_ask_append(self, title) -> bool:
        """True = add to the current data, False = replace it."""
        if self.nn_ds is None or len(self.nn_ds) == 0:
            return False
        return messagebox.askyesno(
            title, f"There are already {len(self.nn_ds)} samples.\n\n"
                   "Yes = add the new samples to them\nNo = replace them")

    def _nn_set_data(self, ds, append=False):
        if append and self.nn_ds is not None:
            ds = ctr_nn.concat_datasets(self.nn_ds, ds)
        self.nn_ds = ds
        self.nn_data_info.set(ds.describe())

    def nn_clear_data(self):
        if self._nn_busy():
            return
        self.nn_ds = None
        self.nn_data_info.set("No data.")

    def nn_import(self):
        if self._nn_busy():
            return
        path = filedialog.askopenfilename(
            title="Import samples", initialdir=DATA_DIR,
            filetypes=[("CSV", "*.csv *.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            ds, info = ctr_nn.load_csv(path, self.model)
        except Exception as e:
            messagebox.showerror("Import", str(e))
            return
        append = self._nn_ask_append("Import")
        self._nn_set_data(ds, append=append)
        msg = f"Imported {info['rows']} samples from {os.path.basename(path)}."
        if info["skipped"]:
            msg += f"\n{info['skipped']} rows skipped (missing joints or x y z)."
        if info["clamped"]:
            msg += (f"\n{info['clamped']} rows were outside the joint limits and were "
                    "projected onto them - check units and tube parameters.")
        if not ds.has_dir or not ds.has_S:
            miss = [n for n, h in (("tip direction", ds.has_dir), ("stability S", ds.has_S))
                    if not h]
            msg += (f"\n\nNot in the file: {', '.join(miss)}. The network learns the tip "
                    "position only for these rows; direction / stability constraints of "
                    "the neural IK are then handled by 'Neural + refine' (physics model).")
        messagebox.showinfo("Import", msg)
        self.status.set(f"Training data: {self.nn_ds.describe()}.")

    def nn_export(self):
        if self.nn_ds is None or len(self.nn_ds) == 0:
            messagebox.showinfo("Export", "No data to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export samples", initialdir=DATA_DIR, initialfile="ctr_samples.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            ctr_nn.save_csv(path, self.model, self.nn_ds)
        except Exception as e:
            messagebox.showerror("Export", str(e))
            return
        self.status.set(f"{len(self.nn_ds)} samples exported to {path}.")

    def nn_train(self):
        if self._nn_busy():
            return
        if self.nn_ds is None or len(self.nn_ds) < 100:
            messagebox.showinfo("Train", "Generate training data first.")
            return
        c = dict(self.nn_cfg)
        epochs = c["epochs"]
        net = ctr_nn.NeuralFK(self.model, c["hidden"], c["layers"],
                              activation=c["activation"])
        tr, va = [], []
        self._nn_prog["loss"] = (tr, va)

        def prog(ep, l_tr, l_va):
            tr.append(l_tr)
            va.append(l_va)
            self._nn_prog["text"] = f"Training: epoch {ep}/{epochs}  val loss {l_va:.2e}"

        def work():
            return ctr_nn.train(net, self.nn_ds, epochs=epochs, batch=c["batch"], lr=c["lr"],
                                lr_final_ratio=c["lr_final_ratio"],
                                scheduler=c["scheduler"],
                                plateau_patience=c["plateau_patience"],
                                plateau_factor=c["plateau_factor"],
                                early_stop=c["early_stop"], keep_best=bool(c["keep_best"]),
                                loss=c["loss"], huber_delta=c["huber_delta"],
                                weight_decay=c["weight_decay"], val_frac=c["val_frac"],
                                weights=(c["w_pos"], c["w_dir"], c["w_S"]),
                                seed=c["train_seed"], progress=prog,
                                stop=self._nn_stop.is_set)

        def done(rep_):
            self.nn_net, self.nn_report = net, rep_
            self.nn_robot = ctr_nn.NeuralRobot(self.model, net)
            self._nn_cfg_refresh()
            self._nn_plot_loss(rep_.train_loss, rep_.val_loss)
            self._nn_show_report(rep_.__dict__)
            self.nn_save(quiet=True)
            self.status.set("Training finished (saved to data/nn_model.pt).")

        self._nn_prog = {"text": "Training ...", "loss": (tr, va)}
        self._nn_run(work, done, "Training")
        self._nn_prog["loss"] = (tr, va)

    def _nn_show_report(self, r):
        def f(v, fmt):
            return "not in data" if not np.isfinite(v) else format(v, fmt)
        self.nn_train_info.set(
            f"Validation (FK vs training data)\n"
            f"  position RMSE : {r['pos_rmse_mm']:.3f} mm   (max {r['pos_max_mm']:.2f} mm)\n"
            f"  position p50 / p90: {f(r.get('pos_p50_mm', float('nan')), '.3f')} / "
            f"{f(r.get('pos_p90_mm', float('nan')), '.3f')} mm\n"
            f"  direction RMSE: {f(r['dir_rmse_deg'], '.3f')} deg\n"
            f"  stability RMSE: {f(r['S_rmse'], '.3f')}\n"
            f"  {r['epochs']} epochs (best {r.get('best_epoch') or r['epochs']}), "
            f"{r['seconds']:.0f} s")

    def nn_save(self, quiet=False):
        if self.nn_net is None:
            if not quiet:
                messagebox.showinfo("Save", "No trained network.")
            return
        ctr_nn.save(NN_FILE, self.nn_net, self.model, self.nn_report,
                    {"samples": len(self.nn_ds) if self.nn_ds is not None else None})
        if not quiet:
            self.status.set("Network saved to data/nn_model.pt.")

    def _nn_try_load(self, quiet=False):
        if not os.path.exists(NN_FILE):
            if not quiet:
                messagebox.showinfo("Load", "data/nn_model.pt not found.")
            return
        try:
            net, rep_, _ = ctr_nn.load(NN_FILE, self.model)
        except Exception as e:
            if not quiet:
                messagebox.showerror("Load", str(e))
            return
        self.nn_net, self.nn_robot = net, ctr_nn.NeuralRobot(self.model, net)
        self._nn_cfg_refresh()
        if rep_:
            self._nn_show_report(rep_)
            self._nn_plot_loss(rep_["train_loss"], rep_["val_loss"])
        self.status.set("Neural network loaded from data/nn_model.pt.")

    def nn_benchmark(self):
        if self._nn_busy():
            return
        if self.nn_robot is None:
            messagebox.showinfo("Benchmark", "Train or load a network first.")
            return
        model = self.model.clone()
        nr = ctr_nn.NeuralRobot(model, self.nn_net)
        smin = STABILITY_WARN if self.nn_excl.get() else None
        ik_kw = self._nn_ik_kwargs()

        def work():
            # targets: FK of random stable configurations, same labelling as training,
            # computed on all CPU cores
            self._nn_prog["text"] = "Benchmark: labelling 300 targets ..."
            ds = ctr_nn.generate_dataset(model, 300, exclude_snap=smin is not None, seed=123)
            Q = np.array([model.x_to_q(x) for x in ds.x])
            T = ds.pos / MM
            out = {}
            # FK speed and accuracy
            t0 = time.perf_counter()
            for q in Q[:200]:
                model.forward(q)
            out["fk_phys_ms"] = (time.perf_counter() - t0) / 200 * 1e3
            t0 = time.perf_counter()
            for q in Q[:200]:
                nr.fk_q(q)
            out["fk_nn_ms"] = (time.perf_counter() - t0) / 200 * 1e3
            t0 = time.perf_counter()
            P, _, _ = nr.fk_q(Q)
            out["fk_nn_batch_us"] = (time.perf_counter() - t0) / len(Q) * 1e6
            out["fk_rmse"] = float(np.sqrt(np.mean(np.sum((P - T * MM) ** 2, 1))))
            # IK on 12 targets
            q0 = model.home()
            for name in SOLVERS:
                errs, ts, ok = [], [], 0
                for k in range(12):
                    self._nn_prog["text"] = f"Benchmark: {name} target {k + 1}/12"
                    t0 = time.perf_counter()
                    if name == SOLVERS[0]:
                        r = inverse_kinematics(model, T[k], q0=q0, reg=1e-3)
                    else:
                        r = neural_ik(nr, T[k], q0, refine=(name == SOLVERS[2]),
                                      **ik_kw)
                    ts.append(time.perf_counter() - t0)
                    errs.append(r.error * MM)
                    ok += r.success
                out[name] = (np.mean(ts) * 1e3, float(np.mean(errs)), float(np.max(errs)), ok)
            return out

        def done(o):
            lines = ["Forward kinematics (300 random configurations)",
                     f"  physics model : {o['fk_phys_ms']:.3f} ms per call",
                     f"  network       : {o['fk_nn_ms']:.3f} ms per call, "
                     f"{o['fk_nn_batch_us']:.1f} us per sample in a batch",
                     f"  network error : RMSE {o['fk_rmse']:.3f} mm",
                     "Inverse kinematics (12 targets, error checked with the physics model)",
                     f"  {'solver':<16}{'time':>9}{'mean err':>11}{'max err':>10}  reached"]
            for name in SOLVERS:
                t, me, mx, ok = o[name]
                lines.append(f"  {name:<16}{t:7.0f}ms{me:9.4f}mm{mx:8.3f}mm  {ok}/12")
            self.nn_bench_info.set("\n".join(lines))
            self.status.set("Benchmark finished.")

        self._nn_run(work, done, "Benchmark")

    # ======================= 3D plot =======================
    def _build_plot(self, parent):
        self.fig = Figure(figsize=(6.2, 6.2))
        self.ax = self.fig.add_subplot(projection="3d")
        self.ax.view_init(elev=20, azim=-60)
        # colour bar of the workspace point cloud (hidden while there is none)
        self.ws_cax = self.fig.add_axes([0.875, 0.22, 0.022, 0.56])
        self.ws_cax.set_visible(False)
        # tip pose banner above the plot (same style as the continum robot simulator)
        self.pose_text = tk.StringVar()
        tk.Label(parent, textvariable=self.pose_text, font=("Consolas", 13, "bold"),
                 foreground="#0d47a1", background="#e3f2fd", justify="left",
                 anchor="w", padx=8, pady=4, relief="groove").pack(
            side="top", fill="x", pady=(0, 4))
        # status line fixed at the bottom; plot and info text share a vertical split
        # whose sash can be dragged to resize them
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(parent, textvariable=self.status, foreground=GRAY).pack(
            side="bottom", anchor="w")
        split = ttk.PanedWindow(parent, orient="vertical")
        split.pack(side="top", fill="both", expand=True)
        # plot tabs: 3D view / 2D views (side and top projections of the robot)
        self.plot_tabs = ttk.Notebook(split)
        split.add(self.plot_tabs, weight=1)
        tab3d = ttk.Frame(self.plot_tabs, padding=(0, 4, 0, 0))
        tab2d = ttk.Frame(self.plot_tabs, padding=(0, 4, 0, 0))
        self.plot_tabs.add(tab3d, text=" 3D view ")
        self.plot_tabs.add(tab2d, text=" 2D views ")
        self.tab2d = tab2d
        self.plot_tabs.bind("<<NotebookTabChanged>>", lambda _e: self.redraw())

        self.fig2d = Figure(figsize=(6.2, 6.2))
        self.canvas2d = FigureCanvasTkAgg(self.fig2d, master=tab2d)
        self.canvas2d.get_tk_widget().pack(fill="both", expand=True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=tab3d)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("pick_event", self._on_3d_pick)
        self.canvas2d.mpl_connect("button_press_event", self._on_2d_press)
        self.canvas2d.mpl_connect("motion_notify_event", self._on_2d_motion)
        self.canvas2d.mpl_connect("button_release_event", self._on_2d_release)
        self.canvas2d.mpl_connect("key_press_event", self._on_2d_key)
        self.canvas2d.mpl_connect("scroll_event", self._on_2d_scroll)

        bar = ttk.Frame(tab3d)
        bar.pack(anchor="w", pady=(2, 2))
        ttk.Button(bar, text="Zoom +", width=8,
                   command=lambda: self.zoom(1 / 1.25)).pack(side="left", padx=2)
        ttk.Button(bar, text="Zoom -", width=8,
                   command=lambda: self.zoom(1.25)).pack(side="left", padx=2)
        ttk.Button(bar, text="Fit robot", command=self.fit_view).pack(side="left", padx=2)
        ttk.Button(bar, text="Reset view", command=self.reset_view).pack(side="left", padx=2)
        ttk.Label(bar, text="  Scroll = zoom,  left-drag = rotate,  right-drag = zoom",
                  foreground=GRAY).pack(side="left")
        # info text (model, load effect, stability): read-only, scrollable
        bottom = ttk.Frame(split)
        split.add(bottom, weight=0)
        self.info_text = tk.Text(bottom, height=4, wrap="none", font=("Consolas", 9),
                                 relief="flat", background=self.root.cget("background"),
                                 state="disabled", cursor="arrow", takefocus=0)
        ys = ttk.Scrollbar(bottom, orient="vertical", command=self.info_text.yview)
        xs = ttk.Scrollbar(bottom, orient="horizontal", command=self.info_text.xview)
        self.info_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.info_text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        bottom.rowconfigure(0, weight=1)
        bottom.columnconfigure(0, weight=1)
        self.info_text.tag_configure("stab", font=("Consolas", 10, "bold"))
        for lab, col in STAB_COLORS.items():
            self.info_text.tag_configure("stab_" + lab, foreground=col)

    def _set_info(self, text, stab_text="", stab_label="unknown"):
        """Replace the info text below the plot (the stability line is coloured)."""
        w = self.info_text
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("end", text)
        if stab_text:
            w.insert("end", "\n" + stab_text, ("stab", "stab_" + stab_label))
        w.configure(state="disabled")

    def _busy(self, msg):
        if msg:
            self.status.set(msg)
            self.root.config(cursor="watch")
            self.root.update_idletasks()
        else:
            self.root.config(cursor="")

    # ---------------- zoom ----------------
    def _on_scroll(self, event):
        self.zoom(1 / 1.15 if event.button == "up" else 1.15)

    def _set_view_box(self, center, scale):
        """Set axis limits = center +/- 0.5*box_aspect*scale (keeps equal scaling)."""
        for set_lim, c, b in zip((self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim),
                                 center, self._box):
            set_lim(c - 0.5 * b * scale, c + 0.5 * b * scale)
        self.canvas.draw_idle()

    def zoom(self, factor):
        """factor < 1 zooms in, > 1 zooms out (about the current view center)."""
        lims = [self.ax.get_xlim(), self.ax.get_ylim(), self.ax.get_zlim()]
        center = [0.5 * (lo + hi) for lo, hi in lims]
        scale = (lims[0][1] - lims[0][0]) / self._box[0] * factor
        self._set_view_box(center, scale)

    def fit_view(self):
        """Zoom to the robot plus any target / path currently shown."""
        st = self.model.forward(self.q)
        pts = [st.p * MM]
        if self.channel is not None:
            pts.append(self.channel.C * MM)
        if self.path is not None:
            pts.append(self.path * MM)
        if self.target is not None:
            pts.append(self.target[None, :] * MM)
        P = np.vstack(pts)
        lo, hi = P.min(axis=0), P.max(axis=0)
        ext = np.maximum(hi - lo, 20.0) * 1.15
        scale = float(np.max(ext / self._box))
        self._set_view_box(0.5 * (lo + hi), scale)

    def reset_view(self):
        self.ax.view_init(elev=20, azim=-60)
        self._set_view_box(self._home_center, 1.0)

    def _init_scene(self):
        """Create the 3D axes and all line artists once (fast updates afterwards)."""
        ax = self.ax
        elev, azim = ax.elev, ax.azim
        ax.cla()
        Lmax = self.model.L[0] * MM
        xy = 0.4 * Lmax
        ax.set_xlim(-xy, xy)
        ax.set_ylim(-xy, xy)
        ax.set_zlim(0, Lmax)
        ax.set_box_aspect((2 * xy, 2 * xy, Lmax))
        self._box = np.array([2 * xy, 2 * xy, Lmax])        # full-view axis ranges
        self._home_center = np.array([0.0, 0.0, 0.5 * Lmax])
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        r = 0.08 * Lmax
        xx, yy = np.meshgrid([-r, r], [-r, r])
        ax.plot_surface(xx, yy, np.zeros_like(xx), color="gray", alpha=0.25)
        self.arrow_len = 0.04 * Lmax
        self.frame_len = 0.09 * Lmax     # tip frame axes (labelled X / Y / Z)
        art = {}
        ax.computed_zorder = False  # keep draw order: outer tube below, inner tube on top
        for i in reversed(range(3)):  # outer tube first
            style = TUBE_STYLE[i]
            art[f"tube{i}"], = ax.plot([], [], [], color=COLORS[i], label=TUBE_NAMES[i],
                                       lw=style["lw"], alpha=style["alpha"],
                                       solid_capstyle="butt", zorder=2 + (2 - i))
        for i in reversed(range(3)):  # a marker where each tube ends
            art[f"end{i}"], = ax.plot([], [], [], "o", color=COLORS[i], mec="black",
                                      mew=0.8, ms=TUBE_STYLE[i]["ms"], zorder=6 + (2 - i))
        self.frame_labels = []
        for j, (name, c) in enumerate(zip("XYZ", TIP_AXIS_COLORS)):
            art[f"frame{j}"], = ax.plot([], [], [], color=c, lw=2.2, zorder=10)
            self.frame_labels.append(ax.text(0, 0, 0, name, color=c, fontsize=9,
                                             fontweight="bold", zorder=11))
        art["path"], = ax.plot([], [], [], "--", color="orange", lw=1.5, label="target path")
        art["traced"], = ax.plot([], [], [], "k-", lw=1.2, label="tip path")
        art["traced_dir"], = ax.plot([], [], [], color="orange", lw=3)
        art["target"], = ax.plot([], [], [], "*", color="orange", ms=14, label="IK target")
        art["target_dir"], = ax.plot([], [], [], color="orange", lw=3)
        art["gravity"], = ax.plot([], [], [], color="#7a3db8", lw=2.5, label="gravity")
        art["gravity_head"], = ax.plot([], [], [], "o", color="#7a3db8", ms=6)
        self.gravity_label = ax.text(0, 0, 0, " g", color="#7a3db8", fontsize=11,
                                     fontweight="bold", visible=False)
        art["tipload"], = ax.plot([], [], [], color="#d6336c", lw=2.5, label="tip force")
        art["chan_wall"], = ax.plot([], [], [], color="#6c757d", lw=0.6, alpha=0.45,
                                    zorder=1)
        art["chan_center"], = ax.plot([], [], [], ":", color="#6c757d", lw=1.0, zorder=1)
        art["contact"], = ax.plot([], [], [], "x", color="#cf222e", ms=7, mew=2,
                                  label="wall contact", zorder=12)
        art["waypoints"], = ax.plot([], [], [], "o", color="#495057", ms=5, mfc="white",
                                    mew=1.2, zorder=13, picker=True, pickradius=7)
        art["wp_sel"], = ax.plot([], [], [], "o", ms=11, mfc="none", mec="#d6336c",
                                 mew=2, zorder=14)
        art["contact_F"], = ax.plot([], [], [], color="#e8590c", lw=2.4, zorder=15,
                                    label="contact force")
        self._force_labels = []
        ax.legend(loc="upper left", fontsize=8)
        ax.view_init(elev=elev, azim=azim)
        self.art = art
        self.ws_scatter = None
        if self.ws_pts is not None:
            self._draw_ws()

    def _set_line(self, key, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        self.art[key].set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])

    @staticmethod
    def _arrow_pts(o, v, head=0.3):
        """One polyline for an arrow from o along v: shaft plus four barbs at the head."""
        e = o + v
        d = v / np.linalg.norm(v)
        a = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        h = head * np.linalg.norm(v)
        pts = [o, e]
        for w in (a, -a, b, -b):
            pts += [e - h * d + 0.5 * h * w, e]
        return pts

    def _load_arrows(self, tip):
        """(gravity arrow, tip-force arrow), each (start, vector) in mm or None."""
        ld = self.model.loads if self.model.loaded else None
        Lmax = self.model.L[0] * MM
        grav = force = None
        g = np.zeros(3) if ld is None else np.asarray(ld.gravity, float) * (ld.density > 0)
        if np.linalg.norm(g) > 0:
            grav = (np.array([0.2 * Lmax, -0.2 * Lmax, 0.6 * Lmax]),
                    g / np.linalg.norm(g) * 0.15 * Lmax)
        f = np.zeros(3) if ld is None else np.asarray(ld.tip_force, float)
        if np.linalg.norm(f) > 0:
            force = (tip, f / np.linalg.norm(f) * 0.1 * Lmax)
        return grav, force

    def _draw_loads(self, tip):
        """Gravity direction (arrow beside the base, dot = head, labelled g) and the tip force."""
        empty = np.empty((0, 3))
        grav, force = self._load_arrows(tip)
        if grav is not None:
            o, v = grav
            self._set_line("gravity", [o, o + v])
            self._set_line("gravity_head", o + v)
            self.gravity_label.set_position_3d(o + v)
            self.gravity_label.set_visible(True)
        else:
            self._set_line("gravity", empty)
            self._set_line("gravity_head", empty)
            self.gravity_label.set_visible(False)
        if force is not None:
            self._set_line("tipload", self._arrow_pts(*force))
        else:
            self._set_line("tipload", empty)

    def _draw_2d(self, st, P):
        """Side (x-z, y-z) and top (x-y) projections of the robot in the 2D tab."""
        fig = self.fig2d
        fig.clear()
        Lmax = self.model.L[0] * MM
        xy = 0.4 * Lmax
        tip = P[-1]
        grav, force = self._load_arrows(tip)
        views = (("Side view (x-z)", 0, 2, (-xy, xy), (0, Lmax)),
                 ("Side view (y-z)", 1, 2, (-xy, xy), (0, Lmax)),
                 ("Top view (x-y)", 0, 1, (-xy, xy), (-xy, xy)))
        gs = fig.add_gridspec(2, 2, height_ratios=(Lmax, 2 * xy))
        slots = (gs[0, 0], gs[0, 1], gs[1, :])
        labels = "xyz"
        editing = self.channel is not None and self.ins_edit.get()
        if self.channel is not None:
            # zoom onto the channel and the robot (also to place waypoints precisely)
            B = np.vstack([self.channel.C * MM, P])
            lo, hi = B.min(axis=0), B.max(axis=0)
            c, half = 0.5 * (lo + hi), np.maximum(0.5 * (hi - lo), 25.0) * 1.25 + 5.0
            lim = [(c[k] - half[k], c[k] + half[k]) for k in range(3)]
            views = tuple((t, i, j, lim[i], lim[j]) for t, i, j, _, _ in views)
            ext = 2 * half
            gs = fig.add_gridspec(2, 2, height_ratios=(ext[2], max(ext[1], 0.3 * ext[2])))
            slots = (gs[0, 0], gs[0, 1], gs[1, :])
        self._ax2d = []

        def arrow(a, o, v, i, j, color, name):
            d = np.array([v[i], v[j]])
            if np.linalg.norm(d) > 1e-3 * np.linalg.norm(v):
                # clipped to the axes (they can lie outside when the view is zoomed)
                a.annotate("", xy=(o[i] + d[0], o[j] + d[1]), xytext=(o[i], o[j]),
                           arrowprops=dict(arrowstyle="-|>", color=color, lw=2),
                           annotation_clip=True)
                a.text(o[i] + d[0], o[j] + d[1], f" {name}", color=color,
                       fontsize=10, fontweight="bold", clip_on=True)
            else:   # arrow along the viewing direction: draw a dot
                a.plot(o[i], o[j], "o", color=color, ms=6)
                a.text(o[i], o[j], f" {name}", color=color, fontsize=10, fontweight="bold",
                       clip_on=True)

        for (title, i, j, xl, yl), slot in zip(views, slots):
            a = fig.add_subplot(slot)
            for k in reversed(range(3)):   # outer tube first
                seg = P[:st.tube_end_idx[k] + 1]
                a.plot(seg[:, i], seg[:, j], color=COLORS[k], lw=TUBE_STYLE[k]["lw"],
                       alpha=TUBE_STYLE[k]["alpha"], solid_capstyle="butt",
                       label=TUBE_NAMES[k])
                e = P[st.tube_end_idx[k]]
                a.plot(e[i], e[j], "o", color=COLORS[k], mec="black", mew=0.8,
                       ms=TUBE_STYLE[k]["ms"])
            if self.channel is not None:
                w = self._chan_wall
                a.plot(w[:, i], w[:, j], color="#6c757d", lw=0.4, alpha=0.4)
                c = self.channel.C * MM
                a.plot(c[:, i], c[:, j], ":", color="#6c757d", lw=1.0)
                cp = getattr(self, "_contact_pts", None)
                if cp is not None and len(cp):
                    a.plot(cp[:, i], cp[:, j], "x", color="#cf222e", ms=6, mew=1.5)
                for tail, head, mag in self._force_arrow_geom():
                    if (np.hypot(head[i] - tail[i], head[j] - tail[j])
                            < 0.2 * np.linalg.norm(head - tail)):
                        # force along the viewing direction: a dot and the value
                        a.plot(head[i], head[j], "o", color="#e8590c", ms=6, zorder=7)
                        a.text(head[i], head[j], f" {mag:.2f} N", color="#e8590c",
                               fontsize=7, fontweight="bold", clip_on=True)
                        continue
                    a.annotate("", xy=(head[i], head[j]), xytext=(tail[i], tail[j]),
                               arrowprops=dict(arrowstyle="-|>", color="#e8590c", lw=2),
                               annotation_clip=True)
                    a.text(tail[i], tail[j], f"{mag:.2f} N", color="#e8590c", fontsize=7,
                           fontweight="bold", clip_on=True)
            if editing:
                W = self.channel.waypoints * MM
                a.plot(W[:, i], W[:, j], "o", color="#495057", ms=6, mfc="white", mew=1.2,
                       zorder=5)
                for k_, w in enumerate(W):
                    a.annotate(str(k_ + 1), (w[i], w[j]), xytext=(4, 4),
                               textcoords="offset points", fontsize=7, color="#495057",
                               annotation_clip=True)
                sel = self._wp_sel
                if sel is not None and sel < len(W):
                    a.plot(W[sel, i], W[sel, j], "o", ms=11, mfc="none", mec="#d6336c",
                           mew=2, zorder=6)
            if self.path is not None:
                p = self.path * MM
                a.plot(p[:, i], p[:, j], "--", color="orange", lw=1.2)
            if self.traced:
                Tr = np.array(self.traced) * MM
                a.plot(Tr[:, i], Tr[:, j], "k-", lw=1.0)
            if self.target is not None:
                t = self.target * MM
                a.plot(t[i], t[j], "*", color="orange", ms=13)
            for ax_k, (name, c) in enumerate(zip("XYZ", TIP_AXIS_COLORS)):
                arrow(a, tip, st.tip_R[:, ax_k] * self.frame_len, i, j, c, name)
            if grav is not None:
                arrow(a, grav[0], grav[1], i, j, "#7a3db8", "g")
            if force is not None:
                arrow(a, force[0], force[1], i, j, "#d6336c", "F")
            if editing and (i, j) in self._zoom2d:
                xl, yl = self._zoom2d[(i, j)]        # mouse-wheel zoom is kept
            a.set_xlim(*xl)
            a.set_ylim(*yl)
            a.set_aspect("equal", adjustable="box")
            self._ax2d.append((a, i, j))
            a.set_title(title, fontsize=10)
            a.set_xlabel(f"{labels[i]} (mm)", fontsize=8)
            a.set_ylabel(f"{labels[j]} (mm)", fontsize=8)
            a.tick_params(labelsize=7)
            a.grid(alpha=0.3)
        fig.tight_layout()
        self.canvas2d.draw_idle()

    def _force_arrow_geom(self):
        """[(tail, head, |F|)] in mm for the contact patches of the current pose: the
        arrow points along the wall force and ends at the contact centre; its length
        grows with |F| (largest patch = longest arrow)."""
        pts = getattr(self, "_force_patches", [])
        if not pts:
            return []
        # scaled to the channel: 1x (small force) to 3x (largest) the mean channel radius
        r = float(np.mean(self.channel.r)) * MM if self.channel is not None else 5.0
        fbig = max(pt["mag"] for pt in pts)
        out = []
        for pt in pts:
            d = pt["F"] / max(pt["mag"], 1e-12)
            length = (1.0 + 2.0 * pt["mag"] / max(fbig, 1e-12)) * r
            head = pt["pos"] * MM
            out.append((head - d * length, head, pt["mag"]))
        return out

    def _draw_force_arrows(self):
        """3D view: contact force arrows with their magnitude (N)."""
        for t in getattr(self, "_force_labels", []):
            t.remove()
        self._force_labels = []
        geo = self._force_arrow_geom()
        if not geo:
            self._set_line("contact_F", np.empty((0, 3)))
            return
        nan = np.full((1, 3), np.nan)
        lines = []
        for tail, head, mag in geo:
            lines += [np.array(self._arrow_pts(tail, head - tail, head=0.25)), nan]
            self._force_labels.append(self.ax.text(*tail, f" {mag:.2f} N", color="#e8590c",
                                                   fontsize=8, fontweight="bold",
                                                   zorder=16))
        self._set_line("contact_F", np.vstack(lines))

    def ins_contact_plot(self):
        """Contact force along the backbone of the current pose (wall-guided model)."""
        if self.model_wall is None:
            messagebox.showinfo("Contact plot", "Turn on 'Rigid wall: contact forces' "
                                                "(Insertion tab) first.")
            return
        st = self.model_wall.forward(self.q)
        if "wall_force" not in st.info:
            return
        s = st.s * MM
        f = np.linalg.norm(st.info["wall_force"], axis=1) / MM      # N/mm
        pen = np.maximum(st.info["wall_pen"], 0.0) * MM
        patches = ctr_insert.contact_patches(st)
        win = tk.Toplevel(self.root)
        win.title("Contact force along the robot")
        fig = Figure(figsize=(7.5, 6.5))
        a1, a2 = fig.add_subplot(211), fig.add_subplot(212, sharex=None)
        a1.plot(s, f, color="#e8590c", lw=1.5)
        a1.fill_between(s, 0, f, color="#e8590c", alpha=0.25)
        for k, pt in enumerate(patches):
            a1.annotate(f"{pt['mag']:.2f} N", (pt["s"] * MM, pt["fmax"] / MM),
                        xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=8, color="#b8440a", fontweight="bold")
        a2.plot(s, pen, color="#495057", lw=1.2)
        d = st.info["d"] * MM
        for a in (a1, a2):
            for i in range(self.model.n):
                a.axvline(d[i], color=COLORS[i], ls="--", lw=0.9,
                          label=f"end of {TUBE_NAMES[i]}" if a is a1 else None)
            a.grid(alpha=0.3)
            a.set_xlim(0, s[-1] * 1.02)
        Fr = sum((pt["F"] for pt in patches), np.zeros(3))
        a1.set_title(f"Total {st.info['contact_force']:.2f} N in {len(patches)} contact "
                     f"region(s);  resultant on the robot [{Fr[0]:.2f}, {Fr[1]:.2f}, "
                     f"{Fr[2]:.2f}] N", fontsize=9)
        a1.set_ylabel("contact force per length (N/mm)")
        a1.legend(fontsize=7, loc="upper left")
        a2.set_ylabel("model penetration (mm)")
        a2.set_xlabel("arc length s from the base plate (mm)")
        fig.tight_layout()
        self._contact_fig = fig
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)
        rows = "\n".join(f"  region {k + 1}: s = {pt['s0'] * MM:6.1f} - {pt['s1'] * MM:6.1f} mm,"
                         f"  |F| = {pt['mag']:6.2f} N,  peak {pt['fmax'] / MM:.3f} N/mm"
                         for k, pt in enumerate(patches))
        ttk.Label(win, text=rows or "  no contact", font=("Consolas", 9),
                  justify="left").pack(anchor="w", padx=6, pady=4)

    def redraw(self):
        if getattr(self, "art", None) is None:
            self._init_scene()
        st = self._disp_model().forward(self.q, with_stability=True)
        P = st.p * MM
        for i in range(3):
            self._set_line(f"tube{i}", P[:st.tube_end_idx[i] + 1])
            self._set_line(f"end{i}", P[st.tube_end_idx[i]])
        tip = P[-1]
        L = self.arrow_len
        for j in range(3):
            end = tip + st.tip_R[:, j] * self.frame_len
            self._set_line(f"frame{j}", [tip, end])
            self.frame_labels[j].set_position_3d(end)
        empty = np.empty((0, 3))
        self._set_line("path", self.path * MM if self.path is not None else empty)
        if self.traced:
            Tr = np.array(self.traced) * MM
            self._set_line("traced", Tr)
            self._set_line("traced_dir", [Tr[-1], Tr[-1] + self.traj_dirs * 2 * L]
                           if self.traj_dirs is not None else empty)
        else:
            self._set_line("traced", empty)
            self._set_line("traced_dir", empty)
        if self.target is not None:
            t = self.target * MM
            self._set_line("target", t)
            self._set_line("target_dir", [t, t + self.target_dir * 2 * L]
                           if self.target_dir is not None else empty)
        else:
            self._set_line("target", empty)
            self._set_line("target_dir", empty)
        self._draw_loads(tip)
        chan_line = ""
        self._contact_pts = empty
        self._force_patches = []
        if self.channel is not None:
            self._set_line("chan_wall", self._chan_wall)
            self._set_line("chan_center", self.channel.C * MM)
            W = self.channel.waypoints[:, :3] * MM
            editing = self.ins_edit.get()
            self._set_line("waypoints", W if editing else empty)
            sel = self._wp_sel
            self._set_line("wp_sel", W[sel] if editing and sel is not None
                           and sel < len(W) else empty)
            cl = ctr_insert.clearance(self.model, st, self.channel)
            self._contact_pts = cl.p[cl.clear < 0] * MM
            self._set_line("contact", self._contact_pts)
            if "wall_force" in st.info:          # wall-guided: contact is allowed
                nc = int(np.sum(st.info["wall_pen"] > 0))
                patches = ctr_insert.contact_patches(st)
                self._force_patches = patches
                Fr = sum((pt["F"] for pt in patches), np.zeros(3))
                fmax = max((pt["fmax"] for pt in patches), default=0.0)
                chan_line = (f"\nRigid wall   : contact force {st.info['contact_force']:.2f} N"
                             f" at {nc} backbone points ({len(patches)} contact regions), "
                             f"max penetration {max(0.0, st.info['max_pen']) * MM:.2f} mm"
                             f"\n               resultant on the robot [{Fr[0]:.2f}, "
                             f"{Fr[1]:.2f}, {Fr[2]:.2f}] N, peak {fmax / MM:.3f} N/mm")
            else:
                chan_line = (f"\nChannel      : min clearance {cl.min * MM:.2f} mm"
                             + (f",  WALL CONTACT at {cl.n_contact} backbone points"
                                if cl.n_contact else "")
                             if np.isfinite(cl.min) else "\nChannel      : robot not inside")
        else:
            for k in ("chan_wall", "chan_center", "contact", "waypoints", "wp_sel"):
                self._set_line(k, empty)
        self._draw_force_arrows()
        self.canvas.draw_idle()
        if self.plot_tabs.select() == str(self.tab2d):   # 2D drawn only while visible
            self._draw_2d(st, P)

        th, ph = angles_from_direction(st.tip_R[:, 2])
        self.pose_text.set(
            f"Tip (world)  X {tip[0]:8.2f}   Y {tip[1]:8.2f}   Z {tip[2]:8.2f}  mm\n"
            f"Tip z-axis   theta {th:7.2f}\N{DEGREE SIGN}   phi {ph + 0.0:7.2f}\N{DEGREE SIGN}")
        extra = f"Model        : {self._disp_model().model_name}"
        walled = "wall_force" in st.info
        if self.model.loaded or walled:
            fr = self.model_free.forward(self.q)
            dv = (st.tip_pos - fr.tip_pos) * MM
            by = ("the loads and the wall" if self.model.loaded and walled
                  else "the wall" if walled else "the loads")
            extra += (f",  tip moved {np.linalg.norm(dv):.2f} mm by {by} "
                      f"[{dv[0]:.2f}, {dv[1]:.2f}, {dv[2]:.2f}]")
        lab = stability_label(st.stability)
        self._set_info(extra + chan_line
                       + ("" if st.converged else "\n(model did not converge)"),
                       f"Stability    : S = {st.stability:7.3f}   [{lab}]", lab)


def main():
    root = tk.Tk()
    App(root)
    try:
        root.mainloop()
    finally:
        ctr_parallel.shutdown()


if __name__ == "__main__":
    main()

