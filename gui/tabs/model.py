"""Model tab: load-free model, or the full model with gravity and a tip load (data/model.json)."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from core.ctr_model import ConcentricTubeRobot
from gui.common import (
    GRAVITY_PRESETS,
    GRAY,
    MODEL_CONFIG,
    MODEL_DEFAULTS,
    entry_row,
    loads_from_config,
    read_floats,
)


class ModelTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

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
        self._settings_actions(box, 3, self.apply_model, self.model_defaults,
                               [self.mdl_loaded, self.mdl_preset, *self.mdl_g, *self.mdl_f,
                                *self.mdl_m, self.mdl_rho])
        self._help(box, 4, "IK, trajectories, the planner and the workspace use the\n"
                           "selected model. Apply saves to data/model.json.\n"
                           "A neural network belongs to the model it was trained with\n"
                           "(retrain after a change). With gravity across z the network\n"
                           "does not assume rotational symmetry. Measured data from a\n"
                           "robot that is not vertical should be used with such a model.")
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
            return False
        if cfg["density"] < 0:
            messagebox.showerror("Invalid input", "The density must be >= 0.")
            return False
        if self.busy():
            return False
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
        self.nn_net = self.nn_robot = self.nn_report = None
        self.nn_train_info.set("No network.")
        self._nn_cfg_refresh()
        self.nn_bench_info.set("")
        self._nn_plot_loss([], [])
        self._nn_try_load(quiet=True)
        note = ("" if self.model.loaded or not cfg["loaded"]
                else "  (all loads are zero - same as load-free)")
        self.status.set(f"Model: {self.model.model_name}{note}. Saved to data/model.json.")

    def model_defaults(self):
        """Load-free model and the default loads (then Apply)."""
        if self.busy():
            return False
        c = MODEL_DEFAULTS
        self.mdl_loaded.set(c["loaded"])
        self.mdl_preset.set(c["preset"])
        for vs, vals in ((self.mdl_g, c["gravity"]), (self.mdl_f, c["tip_force"]),
                         (self.mdl_m, c["tip_moment"])):
            for v, x in zip(vs, vals):
                v.set(f"{x:g}")
        self.mdl_rho.set(f"{c['density']:g}")
        self._model_widgets()
        return self.apply_model()
