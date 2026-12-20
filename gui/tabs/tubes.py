"""Tube Config tab: tube parameters (data/tubes.json) and the snapping design check."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from core.ctr_model import ConcentricTubeRobot, default_tubes, pair_stability_report
from gui.tasks import RESULT_FONT
from gui.common import (
    COLORS,
    CONFIG,
    PARAMS,
    STAB_COLORS,
    TUBE_NAMES,
    check_tubes,
    display_to_tube,
    loads_from_config,
    tube_to_display,
)


class TubesTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= 1. tube parameters =======================
    def _build_tube_tab(self):
        box = self._tab(" Tube Config ")
        tb = ttk.LabelFrame(box, text=" Tubes ", padding=6)
        tb.grid(row=0, column=0, columnspan=4, sticky="ew")
        for j, name in enumerate(TUBE_NAMES):
            tk.Label(tb, text=name, fg=COLORS[j], font=("Segoe UI", 9, "bold")).grid(
                row=0, column=j + 1, padx=3)
        self.tube_vars = [{} for _ in range(3)]
        for r, (key, label) in enumerate(PARAMS, start=1):
            ttk.Label(tb, text=label).grid(row=r, column=0, sticky="w", padx=(0, 6))
            for j in range(3):
                var = tk.StringVar()
                ttk.Entry(tb, textvariable=var, width=9, justify="right").grid(
                    row=r, column=j + 1, padx=3, pady=2)
                self.tube_vars[j][key] = var
        self._fill_tube_entries(self.model.tubes)
        self._settings_actions(tb, len(PARAMS) + 1, self.apply_tubes, self.restore_defaults,
                               [v for d in self.tube_vars for v in d.values()])
        chk = ttk.LabelFrame(box, text=" Snapping check (worst case) ", padding=6)
        chk.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        self.design_info = tk.StringVar()
        ttk.Label(chk, textvariable=self.design_info, font=RESULT_FONT,
                  justify="left").pack(anchor="w")
        self.design_status = tk.Label(chk, text="", font=("Segoe UI", 9, "bold"),
                                      justify="left")
        self.design_status.pack(anchor="w", pady=(4, 0))
        self._help(box, 2, "Curved part is at the distal end of each tube; curvature\n"
                           "radius 0 = straight tube. The inner tube must be the longest\n"
                           "and fit inside the next tube. Apply saves to data/tubes.json.\n\n"
                           "Snapping index = (Ls/L) * lambda * tan(lambda); a tube pair\n"
                           "can never snap if index < 1 (curved parts overlapping, 180 deg\n"
                           "apart). Lower it with less curvature, shorter overlap, shorter\n"
                           "straight sections or torsionally stiffer tubes.")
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
            return False
        errs = check_tubes(vals)
        if errs:
            messagebox.showerror("Invalid tube parameters", "\n".join(errs))
            return False
        if self.busy():
            return False
        tubes = [display_to_tube(TUBE_NAMES[i], v) for i, v in enumerate(vals)]
        self.model = ConcentricTubeRobot(tubes, loads=loads_from_config(self.model_cfg))
        self.model_free = ConcentricTubeRobot(tubes)
        self._ins_update_wall()
        with open(CONFIG, "w", encoding="utf-8") as f:
            json.dump(vals, f, indent=2)
        self.q = self.model.home()
        self.target = self.target_dir = self.path = None
        self.traced, self.traj_results = [], []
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
        if self.busy():
            return False
        self._fill_tube_entries(default_tubes())
        return self.apply_tubes()
