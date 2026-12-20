"""Workspace tab: reachable tip positions as a point cloud, incl. the stability map."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core import ctr_datagen
from core import parallel as ctr_parallel
from core.ctr_model import STABILITY_WARN
from gui.common import entry_row


class WorkspaceTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= workspace =======================
    WS_COLOR_MODES = ("Height z", "Distance from z-axis", "Tip angle from +z",
                      "Stability S")

    def _build_ws_tab(self):
        box = self._tab(" Workspace ")
        sm = ttk.LabelFrame(box, text=" Samples ", padding=6)
        sm.grid(row=0, column=0, columnspan=4, sticky="ew")
        self.ws_n = entry_row(sm, 0, "Number of samples", (3000,))
        ttk.Label(sm, text="Joints to vary").grid(row=1, column=0, sticky="w", pady=2)
        self.ws_mode = tk.StringVar(value="All 6 joints")
        ttk.Combobox(sm, textvariable=self.ws_mode, state="readonly", width=24,
                     values=("All 6 joints", "Translations only (current rotations)")
                     ).grid(row=1, column=1, columnspan=3, sticky="w", padx=2)
        op = ttk.LabelFrame(box, text=" Options ", padding=6)
        op.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Label(op, text="Color by").grid(row=0, column=0, sticky="w", pady=2)
        self.ws_color = tk.StringVar(value=self.WS_COLOR_MODES[0])
        cb = ttk.Combobox(op, textvariable=self.ws_color, state="readonly", width=24,
                          values=self.WS_COLOR_MODES)
        cb.grid(row=0, column=1, columnspan=3, sticky="w", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda _: self._recolor_ws())
        self._actions(box, 2, [("\u25b6 Compute", self.compute_ws), ("\u25a0 Stop", None),
                               ("2D views", self.ws_2d_views), ("Clear", self.clear_ws)])
        self.ws_info = self._result(box, 3)
        self._help(box, 4, "Random joint values within the joint limits; each dot is\n"
                           "one reachable tip position; the colour bar beside the\n"
                           "3D view shows the value of each colour.\n"
                           "Stability S: red = unstable / near snap, green = safe.\n"
                           "Runs on all CPU cores (Neural -> Settings... -> Parallel).")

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
        if self.busy():
            return
        q_now = self.q.copy()
        only_trans = self.ws_mode.get().startswith("Translations")
        model = self.model.clone()
        seed = int(time.time() * 1e3) % (2 ** 31)
        pts, theta, stab = [], [], []      # list.append is thread-safe
        shown = {"k": 0}
        workers = ctr_parallel.workers()

        def on_part(P, T, S):
            pts.extend(P)
            theta.extend(T)
            stab.extend(S)

        def work(task):
            # all CPU cores (core.parallel); the GUI thread only draws
            def part(P, T, S):
                on_part(P, T, S)
                task.report(f"{len(stab)} points on {workers} CPU processes")
            ctr_datagen.workspace(model, n, seed,
                                  q_fixed_alpha=q_now[model.n:] if only_trans else None,
                                  on_part=part, stop=task.stop.is_set)

        def progress(task):
            k = len(stab)
            if k != shown["k"]:
                shown["k"] = k
                self.ws_pts, self.ws_theta, self.ws_S = (np.array(pts[:k]),
                                                         np.array(theta[:k]),
                                                         np.array(stab[:k]))
                self._draw_ws()

        def done(task, _res, err):
            progress(task)
            if err is None:
                self._ws_summary(n, task.elapsed)

        self.ws_info.set("Computing ...")
        self.start_task("Workspace", work, on_progress=progress, on_done=done, interval=400)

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
        if self.busy():
            return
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
