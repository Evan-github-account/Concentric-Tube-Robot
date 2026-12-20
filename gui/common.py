"""Shared constants, file locations and helpers of the GUI."""
from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")

from core.ctr_model import Loads, Tube, default_tubes  # noqa: E402
from core import parallel as ctr_parallel  # noqa: E402
from neural import ctr_nn  # noqa: E402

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


MODEL_DEFAULTS = {"loaded": False, "preset": "Horizontal, gravity -y",
                  "gravity": [0.0, -G, 0.0], "density": 6450.0,
                  "tip_force": [0.0, 0.0, 0.0], "tip_moment": [0.0, 0.0, 0.0]}


def load_model_config() -> dict:
    """{'loaded': bool, 'preset': str, 'gravity': [3] m/s^2, 'density': kg/m^3,
        'tip_force': [3] N, 'tip_moment': [3] N mm}"""
    cfg = json.loads(json.dumps(MODEL_DEFAULTS))     # deep copy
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
