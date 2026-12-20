"""Inverse tab: target position, optional tip direction; the jog buttons and the IK
solver selector shared with the other tabs."""
from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from core.ctr_ik import angles_from_direction, direction_from_angles, inverse_kinematics, track_step
from core.ctr_model import STABILITY_WARN, stability_label
from gui.common import GRAY, MM, SOLVERS, entry_row, read_floats
from neural.ctr_nn import neural_ik


class InverseTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= 3. inverse kinematics =======================
    def _build_ik_tab(self):
        box = self._tab(" Inverse ")
        tg = ttk.LabelFrame(box, text=" Target ", padding=6)
        tg.grid(row=0, column=0, columnspan=4, sticky="ew")
        self.ik_pos = entry_row(tg, 0, "Target x y z (mm)", (20, -40, 170))
        self.use_dir = tk.BooleanVar(value=False)
        ttk.Checkbutton(tg, text="Also match tip direction", variable=self.use_dir,
                        command=self._toggle_ik_dir).grid(row=1, column=0, columnspan=4,
                                                          sticky="w", pady=(8, 2))
        self.ik_dir = entry_row(tg, 2, "   theta, phi (deg)", (40, -90))
        self._ik_dir_entries = tg.grid_slaves(row=2)
        op = ttk.LabelFrame(box, text=" Options ", padding=6)
        op.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self.ik_avoid, self.ik_smin = self._avoid_row(op, 0)
        self.ik_solver = self._solver_row(op, 1)
        self._actions(box, 2, [("\u25b6 Solve", self.solve_ik), ("\u25a0 Stop", None),
                               ("Use current tip", self.use_current_tip),
                               ("Clear", self.clear_target)])
        self.ik_result = self._result(box, 3)
        self._build_jog(box, 4)
        self._help(box, 5, "theta = angle of the tip direction from the +z axis,\n"
                           "phi = its azimuth from the +x axis.\n"
                           "Use current tip copies the tip position / direction of the\n"
                           "current pose into the target fields; Clear removes the target.")
        self._toggle_ik_dir()

    JOG_DIRS = {"up": (0, 0, 1), "down": (0, 0, -1), "left": (-1, 0, 0),
                "right": (1, 0, 0), "forward": (0, 1, 0), "back": (0, -1, 0)}

    def _build_jog(self, parent, row):
        """Buttons that move the IK target by one step along +-x, +-y, +-z and solve.
        Holding a button repeats the step."""
        f = ttk.LabelFrame(parent, text=" Jog tip (moves the target and solves IK) ",
                           padding=6)
        f.grid(row=row, column=0, columnspan=4, sticky="we", pady=(8, 0))
        top = ttk.Frame(f)
        top.grid(row=0, column=0, columnspan=5, sticky="w")
        ttk.Label(top, text="Step (mm)").pack(side="left")
        self.jog_step = tk.StringVar(value="2")
        ttk.Combobox(top, textvariable=self.jog_step, width=5, justify="right",
                     values=("0.1", "0.5", "1", "2", "5", "10")).pack(side="left", padx=4)

        def btn(text, key, r, c):
            b = tk.Button(f, text=text, width=10, repeatdelay=400, repeatinterval=150,
                          command=lambda: self.jog(key))
            b.grid(row=r, column=c, padx=2, pady=2)
            self._action_buttons.append((b, "run"))     # disabled while a task runs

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
        if self.busy():
            return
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
        solver, q0 = self.ik_solver.get(), self.q.copy()
        model, nr = self.model.clone(warm=True), self.nn_robot   # private copy for the thread

        def work(task):
            task.report("solving")
            return self._ik(solver, p, q0, target_dir=d, min_stability=smin, model=model,
                            nn_robot=nr)

        def done(task, res, err):
            if res is not None and not task.stopped:
                self._show_ik(p, d, res, task.elapsed)

        self.start_task("Solve IK", work, on_done=done)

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
