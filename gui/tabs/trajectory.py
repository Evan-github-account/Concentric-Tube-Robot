"""Trajectory tab: line / square / circle / helix, replay, joint plot, motor CSV export."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core.ctr_ik import angles_from_direction, direction_from_angles
from core.ctr_model import STABILITY_WARN
from gui.common import COLORS, DATA_DIR, GRAY, MM, SOLVERS, entry_row, read_floats
from neural import ctr_nn


class TrajectoryTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= 4. trajectory =======================
    def _build_traj_tab(self):
        tab = self._tab(" Trajectory ")
        box = ttk.LabelFrame(tab, text=" Path ", padding=6)
        box.grid(row=0, column=0, columnspan=4, sticky="ew")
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

        self.n_pts = entry_row(box, 2, "Number of points", (60,))
        self._actions(box, 3, [("Preview path", self.preview_path),
                               ("Reset to home tip", self._traj_defaults)])
        com = ttk.LabelFrame(tab, text=" Options ", padding=6)
        com.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self.traj_use_dir = tk.BooleanVar(value=False)
        ttk.Checkbutton(com, text="Keep tip direction constant",
                        variable=self.traj_use_dir,
                        command=self._toggle_traj_dir).grid(row=0, column=0, columnspan=4,
                                                            sticky="w", pady=(0, 2))
        self.traj_dir = entry_row(com, 1, "   theta, phi (deg)", (0, 0))
        self._traj_dir_entries = com.grid_slaves(row=1)
        self.traj_avoid, self.traj_smin = self._avoid_row(com, 2)
        self.traj_solver = self._solver_row(com, 3)
        self._actions(tab, 2, [("\u25b6 Run", self.run_traj), ("\u25a0 Stop", None),
                               ("Replay", self.replay_traj), ("Joint plot", self.joint_plot),
                               ("Export motor CSV...", self.export_traj_motor),
                               ("Clear", self.clear_traj)])
        self.traj_result = self._result(tab, 3)
        self._help(tab, 4, "Run solves the points one after the other (each from the\n"
                           "previous pose) and draws them as they come; Replay shows\n"
                           "the result again; Export motor CSV writes the joint values\n"
                           "for the motor window (Multi-point sequence -> Load CSV).\n"
                           "Fixing the tip direction makes the reachable workspace\n"
                           "much smaller (try radius ~12 mm).")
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
            path = self._make_path()
            d = (direction_from_angles(*read_floats(self.traj_dir))
                 if self.traj_use_dir.get() else None)
            smin = self._min_stab(self.traj_avoid, self.traj_smin)
        except ValueError:
            messagebox.showerror("Invalid input", "Please check the trajectory fields.")
            return
        if self.traj_solver.get() != SOLVERS[0] and self.nn_robot is None:
            messagebox.showerror("Trajectory", "No trained network. Train or load one in "
                                               "the Neural tab.")
            return
        if self.busy():
            return
        self.path, self.traj_dirs, self.traj_smin_val = path, d, smin
        self.target = self.target_dir = None
        self.traced, self.traj_results = [], []
        self.traj_result.set("")
        self._start_traj_worker()

    def _start_traj_worker(self):
        """Solve the trajectory as a background task (on a private copy of the model);
        the GUI thread only draws the new points, so the window stays responsive."""
        solver, path = self.traj_solver.get(), self.path.copy()
        d, smin, q_start = self.traj_dirs, self.traj_smin_val, self.q.copy()
        model = self.model.clone(warm=True)
        nr = (ctr_nn.NeuralRobot(model, self.nn_net)
              if solver != SOLVERS[0] and self.nn_net is not None else None)
        out = []            # list.append is thread-safe

        def work(task):
            q, p_prev = q_start, model.forward(q_start).tip_pos
            for k in range(len(path)):
                if task.stopped:
                    return
                res = self._ik(solver, path[k], q, target_dir=d, min_stability=smin,
                               track_from=p_prev, model=model, nn_robot=nr)
                out.append(res)
                ok = sum(r.success for r in out)
                task.report(f"point {k + 1}/{len(path)}  error {res.error * MM:.4f} mm  "
                            f"reached {ok}/{k + 1}")
                q, p_prev = res.q, path[k]

        def progress(task):
            new = out[len(self.traj_results):]
            if new:
                self.traj_results.extend(new)
                self.traced.extend(r.state.tip_pos for r in new)
                self.q = new[-1].q
                self._set_sliders(self.q)
                self.redraw()

        def done(task, _res, _err):
            progress(task)
            self._traj_summary(task.elapsed)

        self.start_task("Trajectory", work, on_progress=progress, on_done=done, interval=40)

    def _traj_summary(self, dt=None):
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
                + (f", {dt:.1f} s" if dt is not None else ""))
        self.traj_result.set(msg)

    def replay_traj(self):
        if not self.traj_results:
            messagebox.showinfo("Replay", "Run a trajectory first.")
            return
        self.traced = []

        def show(r):
            self.q = r.q
            self.traced.append(r.state.tip_pos)
            self._set_sliders(self.q)
            self.redraw()

        self.start_animation("Replay", self.traj_results, show)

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
        if self.busy():
            return
        self.path = None
        self.traced, self.traj_results = [], []
        self.traj_dirs = None
        self.traj_result.set("")
        self.status.set("Trajectory cleared.")
        self.redraw()
