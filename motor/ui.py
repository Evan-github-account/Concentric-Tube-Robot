"""
6-axis motor control window (separate from the simulator GUI).

3 stepper linear axes (EXCD5014M + slide) and 3 servo rotary axes (MINAS A6 +
hollow reducer), moved as one synchronized 6-axis system (see robot.py).
Settings are kept in data/motors.json.  "Simulation" runs without hardware.
"""
from __future__ import annotations

import csv
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .robot import (SixAxisController, RobotConfig, AxisConfig, Aborted, SafetyStop, NotReady,
                    N_AX,
                    fmt_pos)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CONFIG = os.path.join(DATA_DIR, "motors.json")
SAMPLES = os.path.join(DATA_DIR, "measured_samples.csv")
# column names of waypoint / sample files, in axis order (linear 1-3, rotary 1-3);
# the same names as the simulator's CSV import
CSV_AXES = ["beta1_mm", "beta2_mm", "beta3_mm", "alpha1_deg", "alpha2_deg", "alpha3_deg"]
GRAY = "gray"
COLORS = ["#e41a1c", "#1f5fd6", "#2ca02c"] * 2


class Worker:
    """One background thread for all bus traffic: queued jobs + idle polling."""

    def __init__(self, ctrl: SixAxisController, post):
        self.ctrl, self.post = ctrl, post
        self.jobs: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.busy = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, label, fn, done=None):
        self.jobs.put((label, fn, done))

    def emergency_stop(self):
        self.stop_event.set()
        threading.Thread(target=self.ctrl.stop_all, daemon=True).start()

    def _run(self):
        last = 0.0
        while True:
            try:
                label, fn, done = self.jobs.get(timeout=0.05)
            except queue.Empty:
                if self.ctrl.connected and time.perf_counter() - last > 0.2:
                    last = time.perf_counter()
                    try:
                        self.post("state", (self.ctrl.read_positions(), self.ctrl.read_units(),
                                            self.ctrl.busy(), self.ctrl.alarms()))
                        self.post("fault", self.ctrl.fault)
                    except Exception as e:
                        self.post("log", f"read error: {e}")
                        time.sleep(1.0)
                continue
            self.busy = True
            self.stop_event.clear()
            self.post("log", f"{label} ...")
            try:
                res = fn(self.stop_event)
                self.post("done", (label, done, res))
            except Aborted as e:
                self.post("log", f"{label}: {e}" + (" - press Reset before the next command"
                                                    if self.ctrl.fault else ""))
            except NotReady as e:
                self.post("error", (f"{label} refused", str(e)))
            except SafetyStop as e:
                self.post("error", (label, str(e)))
            except Exception as e:
                self.post("error", (label, f"{type(e).__name__}: {e}"))
            finally:
                self.busy = False
                self.post("fault", self.ctrl.fault)


class MotorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("6-axis motor control - 3 steppers (linear) + 3 servos (rotary), synchronized")
        os.makedirs(DATA_DIR, exist_ok=True)
        try:
            self.cfg = RobotConfig.load(CONFIG)
        except Exception as e:
            messagebox.showerror("Config", f"{CONFIG}:\n{e}\nUsing defaults.")
            self.cfg = RobotConfig.default()
        self.ctrl = SixAxisController(self.cfg)
        self.msgs: queue.Queue = queue.Queue()
        self.worker = Worker(self.ctrl, lambda k, v: self.msgs.put((k, v)))
        self.pos = [None] * N_AX
        self._build()
        self._refresh_axis_labels()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(50, self._pump)

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = self.root
        top = ttk.Frame(r, padding=(8, 8, 8, 0))
        top.pack(fill="x")
        ttk.Button(top, text="Connect", command=self.connect).pack(side="left")
        ttk.Button(top, text="Disconnect", command=self.disconnect).pack(side="left", padx=4)
        self.sim = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Simulation (no hardware)", variable=self.sim).pack(
            side="left", padx=8)
        ttk.Button(top, text="Settings...", command=lambda: SettingsWindow(self)).pack(side="left")
        self.conn_lbl = tk.Label(top, text="Not connected", fg=GRAY,
                                 font=("Segoe UI", 10, "bold"))
        self.conn_lbl.pack(side="left", padx=12)
        tk.Button(top, text="STOP ALL", bg="#cf222e", fg="white", activebackground="#a40e26",
                  font=("Segoe UI", 12, "bold"), width=12, command=self.stop_all).pack(side="right")

        # ---- command interlock state ----
        bn = ttk.Frame(r, padding=(8, 6, 8, 0))
        bn.pack(fill="x")
        self.fault_lbl = tk.Label(bn, text="", anchor="w", font=("Segoe UI", 10, "bold"))
        self.fault_lbl.pack(side="left", fill="x", expand=True)
        ttk.Button(bn, text="Check ready", command=self.check_ready).pack(side="right")
        ttk.Button(bn, text="Reset", command=self.reset).pack(side="right", padx=4)
        self._show_fault(None)

        # ---- axis table ----
        ax = ttk.LabelFrame(r, text=" Axes ", padding=8)
        ax.pack(fill="x", padx=8, pady=8)
        for c, h in enumerate(["Axis", "Position", "", "Motor units", "State", "Target",
                               "Jog", "", ""]):
            ttk.Label(ax, text=h, foreground=GRAY).grid(row=0, column=c, padx=4, sticky="w")
        self.name_lbl, self.unit_lbl, self.pos_var, self.units_var = [], [], [], []
        self.state_lbl, self.tgt_var = [], []
        for i in range(N_AX):
            row = i + 1
            lbl = tk.Label(ax, text="", fg=COLORS[i], anchor="w", width=24)
            lbl.grid(row=row, column=0, sticky="w")
            pv, uv = tk.StringVar(value="-"), tk.StringVar(value="-")
            ttk.Label(ax, textvariable=pv, width=11, anchor="e",
                      font=("Consolas", 10, "bold")).grid(row=row, column=1, padx=(4, 0))
            ul = ttk.Label(ax, text="", width=4)
            ul.grid(row=row, column=2, sticky="w")
            ttk.Label(ax, textvariable=uv, width=12, anchor="e",
                      font=("Consolas", 9)).grid(row=row, column=3, padx=4)
            st = tk.Label(ax, text="-", fg=GRAY, width=18, anchor="w")
            st.grid(row=row, column=4, padx=4)
            tv = tk.StringVar(value="0")
            ttk.Entry(ax, textvariable=tv, width=10, justify="right").grid(row=row, column=5)
            ttk.Button(ax, text="-", width=3, command=lambda i=i: self.jog(i, -1)).grid(
                row=row, column=6, padx=(8, 0))
            ttk.Button(ax, text="+", width=3, command=lambda i=i: self.jog(i, +1)).grid(
                row=row, column=7)
            if self.cfg.axes[i].kind == "stepper":
                ttk.Button(ax, text="Home", width=6, command=lambda i=i: self.home(i)).grid(
                    row=row, column=8, padx=4)
            self.name_lbl.append(lbl)
            self.unit_lbl.append(ul)
            self.pos_var.append(pv)
            self.units_var.append(uv)
            self.state_lbl.append(st)
            self.tgt_var.append(tv)

        js = ttk.Frame(ax)
        js.grid(row=N_AX + 1, column=0, columnspan=9, sticky="w", pady=(8, 0))
        ttk.Label(js, text="Jog step: linear (mm)").pack(side="left")
        self.jog_mm = tk.StringVar(value="1.0")
        ttk.Entry(js, textvariable=self.jog_mm, width=6, justify="right").pack(side="left", padx=4)
        ttk.Label(js, text="   rotary (deg)").pack(side="left")
        self.jog_deg = tk.StringVar(value="5.0")
        ttk.Entry(js, textvariable=self.jog_deg, width=6, justify="right").pack(side="left", padx=4)
        ttk.Label(js, text="   Speed (% of max)").pack(side="left")
        self.speed_pct = tk.StringVar(value="50")
        ttk.Entry(js, textvariable=self.speed_pct, width=5, justify="right").pack(side="left",
                                                                                padx=4)

        rg = ttk.Frame(ax)
        rg.grid(row=N_AX + 2, column=0, columnspan=9, sticky="w", pady=(6, 0))
        ttk.Label(rg, text="Rail gaps (mm):").pack(side="left")
        self.gap_lbl = []
        for name in SixAxisController.RAIL_NAMES:
            ttk.Label(rg, text=f"  {name}").pack(side="left")
            gl = tk.Label(rg, text="-", width=8, anchor="e", font=("Consolas", 10, "bold"))
            gl.pack(side="left")
            self.gap_lbl.append(gl)
        self.gap_info = ttk.Label(rg, text="", foreground=GRAY)
        self.gap_info.pack(side="left", padx=8)

        # ---- synchronized motion ----
        act = ttk.LabelFrame(r, text=" 6-axis synchronized motion ", padding=8)
        act.pack(fill="x", padx=8)
        ttk.Button(act, text="Move all to targets", command=self.move_targets).grid(
            row=0, column=0, sticky="w")
        ttk.Button(act, text="Targets = current position", command=self.copy_positions).grid(
            row=0, column=1, padx=4, sticky="w")
        ttk.Button(act, text="Servo ON", command=lambda: self.enable(True)).grid(
            row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Button(act, text="Servo OFF", command=lambda: self.enable(False)).grid(
            row=1, column=1, padx=4, pady=(6, 0), sticky="w")
        ttk.Button(act, text="Reset (clear alarms)", command=self.reset).grid(
            row=1, column=2, padx=4, pady=(6, 0), sticky="w")
        ttk.Button(act, text="Calibrate: current position = targets",
                   command=self.calibrate).grid(row=2, column=0, columnspan=2, sticky="w",
                                                pady=(6, 0))
        sy = ttk.Frame(act)
        sy.grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(sy, text="Sync error").pack(side="left")
        self.sync_bar = ttk.Progressbar(sy, length=160, maximum=1.0)
        self.sync_bar.pack(side="left", padx=6)
        self.sync_var = tk.StringVar(value="-")
        ttk.Label(sy, textvariable=self.sync_var, font=("Consolas", 9)).pack(side="left")
        self.plan_var = tk.StringVar(value="All axes start together (servos by one broadcast "
                                           "frame) and follow one common profile.")
        ttk.Label(act, textvariable=self.plan_var, foreground=GRAY, justify="left",
                  font=("Consolas", 9)).grid(row=4, column=0, columnspan=3, sticky="w",
                                              pady=(4, 0))
        self.last_msg = tk.StringVar(value="")
        ttk.Label(act, textvariable=self.last_msg, font=("Consolas", 9)).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # ---- multi-point sequence ----
        # lower part as tabs, so the window fits on a laptop screen
        nb = self.lower_nb = ttk.Notebook(r)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self._build_sequence(nb)

        # ---- record ----
        rec = ttk.Frame(nb, padding=8)
        nb.add(rec, text=" Record sample ")
        ttk.Label(rec, text="Records the six positions and the measured tip position "
                            "(CSV for the simulator's Neural import).",
                  foreground=GRAY).grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))
        ttk.Label(rec, text="Tip x y z (mm)").grid(row=0, column=0, sticky="w")
        self.xyz = [tk.StringVar() for _ in range(3)]
        for k, v in enumerate(self.xyz):
            ttk.Entry(rec, textvariable=v, width=10, justify="right").grid(row=0, column=1 + k,
                                                                          padx=2)
        ttk.Button(rec, text="Record sample", command=self.record).grid(row=0, column=4, padx=6)
        ttk.Button(rec, text="File...", command=self.choose_samples).grid(row=0, column=5)
        self.samples_path = SAMPLES
        self.rec_info = tk.StringVar()
        ttk.Label(rec, textvariable=self.rec_info, foreground=GRAY).grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(4, 0))
        self._update_rec_info()

        # ---- log ----
        lg = ttk.Frame(nb, padding=4)
        nb.add(lg, text=" Log ")
        self.log_txt = tk.Text(lg, height=10, font=("Consolas", 9), state="disabled")
        self.log_txt.pack(fill="both", expand=True)

    def _refresh_axis_labels(self):
        for i, a in enumerate(self.cfg.axes):
            self.name_lbl[i].config(text=f"{a.name} [{a.kind}]" + ("" if a.enabled else " (off)"))
            self.unit_lbl[i].config(text=a.unit)
        self._show_gaps()
        if hasattr(self, "seq_tree"):
            self._seq_headings()
            self._seq_refresh(self._seq_selected())

    # ------------------------------------------------------------------ messages
    def log(self, msg):
        if hasattr(self, "last_msg"):
            self.last_msg.set(msg.splitlines()[0][:110])
        self.log_txt.config(state="normal")
        self.log_txt.insert("end", time.strftime("%H:%M:%S  ") + msg + "\n")
        self.log_txt.see("end")
        self.log_txt.config(state="disabled")

    def _pump(self):
        try:
            while True:
                k, v = self.msgs.get_nowait()
                if k == "state":
                    self._show_state(*v)
                elif k == "progress":
                    pos, err = v
                    self._show_state(pos, None, None, None)
                    for i, v in enumerate(pos):
                        if v is not None:
                            self.state_lbl[i].config(text="moving", fg="#1f5fd6")
                    if err is not None:
                        self._show_sync(err)
                elif k == "fault":
                    self._show_fault(v)
                elif k == "seq_step":
                    if 0 <= v < len(self.seq):
                        self.seq_tree.selection_set(f"p{v}")
                        self.seq_tree.see(f"p{v}")
                elif k == "log":
                    self.log(v)
                elif k == "done":
                    label, done, res = v
                    self.log(f"{label}: done" + (f"  {self._report_text(res)}"
                                                 if isinstance(res, dict) else ""))
                    if isinstance(res, dict):
                        self.plan_var.set(self._report_text(res))
                    if done:
                        done(res)
                elif k == "error":
                    label, msg = v
                    self.log(f"{label}: ERROR {msg}")
                    messagebox.showerror(label, msg)
        except queue.Empty:
            pass
        self.root.after(50, self._pump)

    def _report_text(self, r: dict) -> str:
        if not r.get("T"):
            return "already at target"
        s = (f"T = {r['T']:.2f} s (accel {r['ta']:.2f} s), took {r['elapsed']:.2f} s, "
             f"start skew {r['skew_ms']:.1f} ms, max sync error {r['sync_max']:.3f}")
        if r.get("notes"):
            s += "\n" + "\n".join(r["notes"])
        return s

    def _show_sync(self, err):
        tol = max(self.cfg.sync_tol, 1e-9)
        self.sync_bar["value"] = min(err / tol, 1.0)
        self.sync_var.set(f"{err:.3f} / {tol:g} (mm / deg)")

    def _show_fault(self, fault):
        if not self.ctrl.connected:
            self.fault_lbl.config(text="Not connected", fg=GRAY, bg=self.root.cget("bg"))
        elif fault:
            self.fault_lbl.config(text=f"  FAULT: {fault}  -  check the machine, then press "
                                       "Reset. New commands are refused.", fg="white",
                                  bg="#cf222e")
        else:
            self.fault_lbl.config(text="  Ready - each command starts only after the previous "
                                       "one finished without error", fg="#1a7f37",
                                  bg=self.root.cget("bg"))

    def _show_gaps(self):
        c = self.cfg
        if not c.rail_enabled:
            for gl in self.gap_lbl:
                gl.config(text="-", fg=GRAY)
            self.gap_info.config(text="(gap check off - Settings)")
            return
        for gl, g in zip(self.gap_lbl, self.ctrl.rail_gaps(self.pos)):
            if g is None:
                gl.config(text="-", fg=GRAY)
            else:
                gl.config(text=f"{g:.2f}", fg="#cf222e" if g < c.rail_min_gap else "#1a7f37")
        self.gap_info.config(text=f"(min {c.rail_min_gap:g})")

    def _show_state(self, pos, units, busy, alarms):
        self.pos = list(pos)
        self._show_gaps()
        for i in range(N_AX):
            self.pos_var[i].set(fmt_pos(self.cfg.axes[i], pos[i]))
            if units is not None:
                self.units_var[i].set("-" if units[i] is None else f"{units[i]:.0f}")
            if alarms is not None:
                if pos[i] is None:
                    self.state_lbl[i].config(text="not connected", fg=GRAY)
                elif alarms[i]:
                    self.state_lbl[i].config(text=f"ALARM {alarms[i]}", fg="#cf222e")
                elif busy[i]:
                    self.state_lbl[i].config(text="moving", fg="#1f5fd6")
                else:
                    self.state_lbl[i].config(text="ready", fg="#1a7f37")

    def _progress(self, pos, err):
        self.msgs.put(("progress", (pos, err)))

    # ------------------------------------------------------------------ helpers
    def _need_conn(self):
        if not self.ctrl.connected:
            messagebox.showinfo("Motors", "Connect first.")
            return False
        if self.worker.busy:
            messagebox.showinfo("Motors", "Busy - wait or press STOP ALL.")
            return False
        return True

    def _speed(self):
        try:
            p = float(self.speed_pct.get())
        except ValueError:
            p = 50.0
        return min(max(p, 1.0), 100.0) / 100.0

    def _read_targets(self):
        return [None if v.get().strip() == "" else float(v.get()) for v in self.tgt_var]

    # ------------------------------------------------------------------ actions
    def connect(self):
        if self.worker.busy:
            return
        sim = self.sim.get()
        try:
            start = [t if t is not None else 0.0 for t in self._read_targets()]
        except ValueError:
            start = [0.0] * N_AX

        def work(_):
            self.ctrl.connect(simulate=sim, start_positions=start)
            return sim

        def done(s):
            n = sum(d is not None for d in self.ctrl.drives)
            self.conn_lbl.config(text=("SIMULATION" if s else "Connected") + f" ({n} axes)",
                                 fg="#d48806" if s else "#1a7f37")

        self.worker.submit("Connect", work, done)

    def disconnect(self):
        self.worker.emergency_stop()
        self.worker.submit("Disconnect", lambda _: self.ctrl.disconnect(),
                           lambda _: (self.conn_lbl.config(text="Not connected", fg=GRAY),
                                      self._show_state([None] * N_AX, [None] * N_AX,
                                                       [None] * N_AX, [None] * N_AX)))

    def stop_all(self):
        self.worker.emergency_stop()
        self.log("STOP ALL")

    def move_targets(self):
        if not self._need_conn():
            return
        try:
            tgt = self._read_targets()
        except ValueError:
            messagebox.showerror("Targets", "Targets must be numbers (empty = keep the axis).")
            return
        sp = self._speed()
        self.worker.submit("Move", lambda ev: self.ctrl.move(tgt, sp, ev, self._progress))

    def copy_positions(self):
        for i, v in enumerate(self.pos):
            if v is not None:
                self.tgt_var[i].set(fmt_pos(self.cfg.axes[i], v))

    def jog(self, i, sgn):
        if not self._need_conn():
            return
        try:
            step = float(self.jog_mm.get() if self.cfg.axes[i].kind == "stepper"
                         else self.jog_deg.get())
        except ValueError:
            return
        self.worker.submit(f"Jog {self.cfg.axes[i].name}",
                           lambda ev: self.ctrl.jog(i, sgn * step, ev, self._progress))

    def home(self, i):
        if not self._need_conn():
            return
        if not messagebox.askokcancel("Home", f"Home {self.cfg.axes[i].name}?\n"
                                              "Make sure nothing is in the way."):
            return
        self.worker.submit(f"Home {self.cfg.axes[i].name}",
                           lambda ev: self.ctrl.home(i, ev, self._progress))

    def enable(self, on):
        if not self._need_conn():
            return
        self.worker.submit("Servo " + ("ON" if on else "OFF"),
                           lambda ev: self.ctrl.enable(on, kinds=("servo",)))

    def reset(self):
        if not self.ctrl.connected:
            messagebox.showinfo("Motors", "Connect first.")
            return
        if self.worker.busy:
            messagebox.showinfo("Motors", "Busy - wait or press STOP ALL.")
            return
        self.worker.submit("Reset", lambda ev: self.ctrl.reset(),
                           lambda _: self.log("all axes ready"))

    def check_ready(self):
        if not self.ctrl.connected:
            messagebox.showinfo("Motors", "Connect first.")
            return

        def done(problems):
            if problems:
                messagebox.showwarning("Check ready", "\n".join(problems))
            else:
                self.log("check: all axes ready")

        self.worker.submit("Check ready", lambda ev: self.ctrl.readiness(), done)

    def calibrate(self):
        if not self._need_conn():
            return
        try:
            tgt = self._read_targets()
        except ValueError:
            messagebox.showerror("Calibrate", "Targets must be numbers.")
            return
        names = [f"{self.cfg.axes[i].name} = {t:g} {self.cfg.axes[i].unit}"
                 for i, t in enumerate(tgt) if t is not None]
        if not messagebox.askokcancel(
                "Calibrate", "Define the CURRENT motor positions as\n\n" + "\n".join(names) +
                             "\n\n(the motors do not move; offsets are saved to motors.json)"):
            return

        def work(_):
            self.ctrl.calibrate(tgt)
            self.cfg.save(CONFIG)

        self.worker.submit("Calibrate", work)

    # ------------------------------------------------------------------ sequence
    def _build_sequence(self, nb):
        sq = ttk.Frame(nb, padding=8)
        nb.add(sq, text=" Multi-point sequence ")
        self.seq: list = []          # [{"pos": [6 | None], "speed_pct": float | None, "dwell": s}]
        cols = ["n"] + [f"a{i}" for i in range(N_AX)] + ["speed", "dwell"]
        tv = self.seq_tree = ttk.Treeview(sq, columns=cols, show="headings", height=7,
                                          selectmode="browse")
        tv.heading("n", text="#")
        tv.column("n", width=34, anchor="e")
        for i in range(N_AX):
            tv.column(f"a{i}", width=78, anchor="e")
        tv.heading("speed", text="Speed %")
        tv.column("speed", width=62, anchor="e")
        tv.heading("dwell", text="Dwell s")
        tv.column("dwell", width=58, anchor="e")
        tv.grid(row=0, column=0, rowspan=4, sticky="nsew")
        sb = ttk.Scrollbar(sq, orient="vertical", command=tv.yview)
        sb.grid(row=0, column=1, rowspan=4, sticky="ns")
        tv.configure(yscrollcommand=sb.set)
        tv.bind("<Double-1>", lambda e: self.seq_to_targets())
        self._seq_headings()

        ed = ttk.Frame(sq)
        ed.grid(row=0, column=2, sticky="nw", padx=(8, 0))
        for k, (txt, cmd) in enumerate([
                ("Teach (add current position)", self.seq_teach),
                ("Add targets as point", self.seq_add_targets),
                ("Update point from targets", self.seq_update),
                ("Point -> targets", self.seq_to_targets),
                ("Delete point", self.seq_delete)]):
            ttk.Button(ed, text=txt, command=cmd).grid(row=k, column=0, columnspan=2,
                                                       sticky="ew", pady=1)
        ttk.Button(ed, text="Up", command=lambda: self.seq_shift(-1)).grid(row=5, column=0,
                                                                          sticky="ew", pady=1)
        ttk.Button(ed, text="Down", command=lambda: self.seq_shift(1)).grid(row=5, column=1,
                                                                           sticky="ew", pady=1)
        ttk.Button(ed, text="Clear all", command=self.seq_clear).grid(row=6, column=0,
                                                                      columnspan=2, sticky="ew",
                                                                      pady=1)

        pr = ttk.Frame(sq)
        pr.grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(pr, text="New points: speed %").pack(side="left")
        self.seq_speed = tk.StringVar(value="")
        ttk.Entry(pr, textvariable=self.seq_speed, width=5, justify="right").pack(side="left",
                                                                                padx=4)
        ttk.Label(pr, text="(empty = global)   dwell s").pack(side="left")
        self.seq_dwell = tk.StringVar(value="0")
        ttk.Entry(pr, textvariable=self.seq_dwell, width=5, justify="right").pack(side="left",
                                                                                padx=4)
        ttk.Label(pr, text="   Repeat (0 = until STOP)").pack(side="left")
        self.seq_repeat = tk.StringVar(value="1")
        ttk.Entry(pr, textvariable=self.seq_repeat, width=4, justify="right").pack(side="left",
                                                                                 padx=4)

        rn = ttk.Frame(sq)
        rn.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(rn, text="Run sequence", command=lambda: self.seq_run(False)).pack(side="left")
        ttk.Button(rn, text="Run from selected", command=lambda: self.seq_run(True)).pack(
            side="left", padx=4)
        ttk.Button(rn, text="Go to selected", command=self.seq_goto).pack(side="left")
        ttk.Button(rn, text="Load CSV...", command=self.seq_load).pack(side="left", padx=(16, 4))
        ttk.Button(rn, text="Save CSV...", command=self.seq_save).pack(side="left")
        self.seq_info = tk.StringVar(value="0 points")
        ttk.Label(rn, textvariable=self.seq_info, foreground=GRAY).pack(side="left", padx=10)

    def _seq_headings(self):
        for i, a in enumerate(self.cfg.axes):
            self.seq_tree.heading(f"a{i}", text=f"{a.name[:9]} ({a.unit})")

    def _seq_refresh(self, select: int | None = None):
        tv = self.seq_tree
        tv.delete(*tv.get_children())
        for k, st in enumerate(self.seq):
            vals = [k + 1] + [("keep" if v is None else fmt_pos(self.cfg.axes[i], v))
                              for i, v in enumerate(st["pos"])]
            vals += ["global" if st["speed_pct"] is None else f"{st['speed_pct']:g}",
                     f"{st['dwell']:g}"]
            tv.insert("", "end", iid=f"p{k}", values=vals)
        if select is not None and 0 <= select < len(self.seq):
            tv.selection_set(f"p{select}")
            tv.see(f"p{select}")
        self.seq_info.set(f"{len(self.seq)} points")

    def _seq_selected(self) -> int | None:
        sel = self.seq_tree.selection()
        return int(sel[0][1:]) if sel else None

    def _seq_params(self):
        s = self.seq_speed.get().strip()
        sp = None if s == "" else min(max(float(s), 1.0), 100.0)
        dw = max(0.0, float(self.seq_dwell.get() or 0))
        return sp, dw

    def _seq_insert(self, pos):
        try:
            sp, dw = self._seq_params()
        except ValueError:
            messagebox.showerror("Sequence", "Speed % and dwell must be numbers.")
            return
        k = self._seq_selected()
        k = len(self.seq) if k is None else k + 1          # insert after the selection
        self.seq.insert(k, {"pos": list(pos), "speed_pct": sp, "dwell": dw})
        self._seq_refresh(k)

    def seq_teach(self):
        if not self.ctrl.connected or any(v is None for i, v in enumerate(self.pos)
                                          if self.cfg.axes[i].enabled):
            messagebox.showinfo("Teach", "Connect first (positions are read from the axes).")
            return
        if self.worker.busy:
            messagebox.showinfo("Teach", "Wait until the motion has finished.")
            return
        self._seq_insert([None if v is None else round(v, 4) for v in self.pos])

    def seq_add_targets(self):
        try:
            self._seq_insert(self._read_targets())
        except ValueError:
            messagebox.showerror("Sequence", "Targets must be numbers (empty = keep the axis).")

    def seq_update(self):
        k = self._seq_selected()
        if k is None:
            messagebox.showinfo("Sequence", "Select a point first.")
            return
        try:
            pos = self._read_targets()
            sp, dw = self._seq_params()
        except ValueError:
            messagebox.showerror("Sequence", "Targets, speed % and dwell must be numbers.")
            return
        self.seq[k] = {"pos": pos, "speed_pct": sp, "dwell": dw}
        self._seq_refresh(k)

    def seq_to_targets(self):
        k = self._seq_selected()
        if k is None:
            return
        st = self.seq[k]
        for i, v in enumerate(st["pos"]):
            self.tgt_var[i].set("" if v is None else fmt_pos(self.cfg.axes[i], v))
        self.seq_speed.set("" if st["speed_pct"] is None else f"{st['speed_pct']:g}")
        self.seq_dwell.set(f"{st['dwell']:g}")

    def seq_delete(self):
        k = self._seq_selected()
        if k is not None:
            del self.seq[k]
            self._seq_refresh(min(k, len(self.seq) - 1))

    def seq_shift(self, d):
        k = self._seq_selected()
        if k is None or not 0 <= k + d < len(self.seq):
            return
        self.seq[k], self.seq[k + d] = self.seq[k + d], self.seq[k]
        self._seq_refresh(k + d)

    def seq_clear(self):
        if self.seq and messagebox.askokcancel("Sequence", f"Delete all {len(self.seq)} points?"):
            self.seq = []
            self._seq_refresh()

    def _seq_steps(self):
        g = self._speed()
        return [{"pos": st["pos"], "dwell": st["dwell"],
                 "speed": g if st["speed_pct"] is None else st["speed_pct"] / 100.0}
                for st in self.seq]

    def seq_run(self, from_selected: bool):
        if not self._need_conn():
            return
        if not self.seq:
            messagebox.showinfo("Sequence", "Add points first (Teach / Add targets / Load CSV).")
            return
        try:
            repeat = int(float(self.seq_repeat.get() or 1))
        except ValueError:
            messagebox.showerror("Sequence", "Repeat must be a whole number.")
            return
        start = 0
        if from_selected:
            start = self._seq_selected()
            if start is None:
                messagebox.showinfo("Sequence", "Select the point to start from.")
                return
        steps = self._seq_steps()
        n = len(steps)
        rounds = "until STOP" if repeat <= 0 else f"{repeat}x"
        if not messagebox.askokcancel("Sequence", f"Run points {start + 1}..{n}, {rounds}?\n\n"
                                                  "Every point starts only after the previous "
                                                  "one finished without error."):
            return

        def on_step(rnd, k, rep):
            self.msgs.put(("seq_step", k))
            self.msgs.put(("log", f"round {rnd + 1}, point {k + 1}/{n}: sync max "
                                  f"{rep.get('sync_max', 0):.3f}, {rep.get('elapsed', 0):.2f} s"))

        self.worker.submit(f"Sequence ({n} points, {rounds})", lambda ev: self.ctrl.run_sequence(
            steps, repeat, start, ev, self._progress, on_step),
            lambda reps: self.log(f"sequence finished: {len(reps)} moves"))

    def seq_goto(self):
        if not self._need_conn():
            return
        k = self._seq_selected()
        if k is None:
            messagebox.showinfo("Sequence", "Select a point first.")
            return
        st = self._seq_steps()[k]
        self.worker.submit(f"Go to point {k + 1}", lambda ev: self.ctrl.run_sequence(
            [st], 1, 0, ev, self._progress))

    def seq_load(self):
        path = filedialog.askopenfilename(
            title="Sequence CSV (columns " + " ".join(CSV_AXES) + " [speed_pct dwell_s])",
            initialdir=DATA_DIR, filetypes=[("CSV", "*.csv *.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            seq = read_sequence(path)
        except Exception as e:
            messagebox.showerror("Sequence", str(e))
            return
        if self.seq and not messagebox.askokcancel(
                "Sequence", f"Replace the current {len(self.seq)} points with {len(seq)} "
                            f"points from\n{path}?"):
            return
        self.seq = seq
        self._seq_refresh(0)
        self.log(f"loaded {len(seq)} points from {path}")

    def seq_save(self):
        if not self.seq:
            messagebox.showinfo("Sequence", "The sequence is empty.")
            return
        path = filedialog.asksaveasfilename(title="Save sequence", initialdir=DATA_DIR,
                                            initialfile="sequence.csv", defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        write_sequence(path, self.seq)
        self.log(f"saved {len(self.seq)} points to {path}")

    # ------------------------------------------------------------------ record
    def choose_samples(self):
        p = filedialog.asksaveasfilename(title="Samples file", initialdir=DATA_DIR,
                                         initialfile=os.path.basename(self.samples_path),
                                         defaultextension=".csv", confirmoverwrite=False,
                                         filetypes=[("CSV", "*.csv")])
        if p:
            self.samples_path = p
            self._update_rec_info()

    def _update_rec_info(self):
        n = 0
        if os.path.exists(self.samples_path):
            with open(self.samples_path, encoding="utf-8") as f:
                n = max(0, sum(1 for ln in f if ln.strip()) - 1)
        self.rec_info.set(f"{n} samples in {self.samples_path}")

    def record(self):
        if not self.ctrl.connected or any(v is None for v in self.pos):
            messagebox.showinfo("Record", "Connect all six axes first.")
            return
        if self.worker.busy:
            messagebox.showinfo("Record", "Wait until the motion has finished.")
            return
        try:
            xyz = [float(v.get()) for v in self.xyz]
        except ValueError:
            messagebox.showerror("Record", "Enter the measured tip x y z in mm.")
            return
        new = not os.path.exists(self.samples_path)
        with open(self.samples_path, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(CSV_AXES + ["x_mm", "y_mm", "z_mm"])
            w.writerow([f"{v:.4f}" for v in self.pos] + [f"{v:.4f}" for v in xyz])
        self.log("recorded " + ", ".join(fmt_pos(self.cfg.axes[i], v)
                                         for i, v in enumerate(self.pos))
                 + " -> " + ", ".join(f"{v:g}" for v in xyz))
        for v in self.xyz:
            v.set("")
        self._update_rec_info()

    def on_close(self):
        self.worker.emergency_stop()
        try:
            self.ctrl.disconnect()
        except Exception:
            pass
        self.root.destroy()


def read_sequence(path: str) -> list:
    """Sequence CSV: header with CSV_AXES (missing column / empty cell = keep the axis)
    and optional speed_pct (empty = global speed) and dwell_s."""
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("Empty file.")
    sep = max([",", ";", "\t"], key=lines[0].count)
    head = [h.strip().lower() for h in lines[0].split(sep)]
    idx = [head.index(c) if c in head else None for c in CSV_AXES]
    if all(k is None for k in idx):
        raise ValueError("No axis columns. Header must contain: " + ",".join(CSV_AXES))
    i_sp = head.index("speed_pct") if "speed_pct" in head else None
    i_dw = head.index("dwell_s") if "dwell_s" in head else None

    def cell(parts, k):
        return float(parts[k]) if k is not None and k < len(parts) and parts[k] else None

    seq = []
    for n, ln in enumerate(lines[1:], start=2):
        parts = [p.strip() for p in ln.split(sep)]
        try:
            sp, dw = cell(parts, i_sp), cell(parts, i_dw)
            seq.append({"pos": [cell(parts, k) for k in idx],
                        "speed_pct": None if sp is None else min(max(sp, 1.0), 100.0),
                        "dwell": max(0.0, dw or 0.0)})
        except ValueError:
            raise ValueError(f"Line {n}: not a number") from None
    if not seq:
        raise ValueError("No rows.")
    return seq


def write_sequence(path: str, seq: list):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_AXES + ["speed_pct", "dwell_s"])
        for st in seq:
            w.writerow(["" if v is None else f"{v:.4f}" for v in st["pos"]] +
                       ["" if st["speed_pct"] is None else f"{st['speed_pct']:g}",
                        f"{st['dwell']:g}"])


# ----------------------------------------------------------------------------
# Settings window
# ----------------------------------------------------------------------------
FIELDS = [  # (attr, header, width)
    ("enabled", "On", 3), ("name", "Name", 18), ("port", "Port", 7), ("slave", "Slave", 5),
    ("baud", "Baud", 7), ("parity", "Parity", 5), ("per_rev", "Units/rev", 9),
    ("ratio", "Lead|Gear", 8), ("sign", "Sign", 4), ("offset", "Offset", 11),
    ("max_speed", "Max speed", 8), ("min", "Min", 8), ("max", "Max", 8),
]
GLOBALS = [  # (attr, label)
    ("accel_time_s", "Common acceleration time (s)"),
    ("sync_tol", "Max sync error during a move (mm / deg)"),
    ("limit_tol", "Allowed soft-limit overshoot during a move"),
    ("target_tol", "Final position tolerance (mm / deg)"),
]


class SettingsWindow:
    def __init__(self, app: MotorApp):
        self.app = app
        w = self.win = tk.Toplevel(app.root)
        w.title("Motor settings")
        w.transient(app.root)
        f = ttk.Frame(w, padding=10)
        f.pack(fill="both", expand=True)
        for c, (_, h, _) in enumerate(FIELDS):
            ttk.Label(f, text=h, foreground=GRAY).grid(row=0, column=c, padx=2, sticky="w")
        self.vars = []
        for i, a in enumerate(app.cfg.axes):
            row = {}
            for c, (attr, _, width) in enumerate(FIELDS):
                if attr == "enabled":
                    v = tk.BooleanVar(value=a.enabled)
                    ttk.Checkbutton(f, variable=v).grid(row=i + 1, column=c)
                elif attr == "parity":
                    v = tk.StringVar(value=a.parity)
                    ttk.Combobox(f, textvariable=v, values=["N", "E", "O"], width=width,
                                 state="readonly").grid(row=i + 1, column=c, padx=2)
                else:
                    val = getattr(a, attr)
                    v = tk.StringVar(value=f"{val:g}" if isinstance(val, float) else str(val))
                    ttk.Entry(f, textvariable=v, width=width,
                              justify="left" if attr in ("name", "port") else "right").grid(
                        row=i + 1, column=c, padx=2, pady=1)
                row[attr] = v
            self.vars.append(row)
        ttk.Label(f, foreground=GRAY, justify="left", text=(
            "Stepper (linear): Units/rev = pulses per rev (EXCD 'div'), Lead = mm per rev, "
            "Max speed mm/s, Min/Max mm.\n"
            "Servo (rotary): Units/rev = command units per motor rev (Pr0.08, or 8388608 with "
            "a 1:1 electronic gear), Gear = reducer ratio, Max speed deg/s, Min/Max deg.\n"
            "Offset = motor units at position 0 (set by Calibrate). Sign = -1 reverses the "
            "direction. Axes on one port need the same baud / parity.")
        ).grid(row=N_AX + 1, column=0, columnspan=len(FIELDS), sticky="w", pady=(6, 6))

        g = ttk.LabelFrame(f, text=" Synchronization ", padding=6)
        g.grid(row=N_AX + 2, column=0, columnspan=len(FIELDS), sticky="ew")
        self.gvars = {}
        for k, (attr, label) in enumerate(GLOBALS):
            ttk.Label(g, text=label).grid(row=k, column=0, sticky="w")
            v = tk.StringVar(value=f"{getattr(app.cfg, attr):g}")
            ttk.Entry(g, textvariable=v, width=8, justify="right").grid(row=k, column=1, padx=4)
            self.gvars[attr] = v
        self.bcast = tk.BooleanVar(value=app.cfg.servo_broadcast)
        ttk.Checkbutton(g, text="Start the servos with one broadcast frame (needs Pr5.42 bit 1 "
                                "= 0, the default)", variable=self.bcast).grid(
            row=len(GLOBALS), column=0, columnspan=3, sticky="w")
        self.shortest = tk.BooleanVar(value=app.cfg.shortest_rotation)
        ttk.Checkbutton(g, text="Servo axes take the shorter way (targets modulo 360 deg)",
                        variable=self.shortest).grid(row=len(GLOBALS) + 1, column=0,
                                                     columnspan=3, sticky="w")

        self._build_rail(f, N_AX + 3)

        b = ttk.Frame(f)
        b.grid(row=N_AX + 4, column=0, columnspan=len(FIELDS), sticky="e", pady=(8, 0))
        ttk.Button(b, text="Save", command=self.save).pack(side="left", padx=4)
        ttk.Button(b, text="Cancel", command=w.destroy).pack(side="left")

    def _build_rail(self, f, row):
        c = self.app.cfg
        r = ttk.LabelFrame(f, text=" Linear rail: clear distances between the carriages ",
                           padding=6)
        r.grid(row=row, column=0, columnspan=len(FIELDS), sticky="ew", pady=(8, 0))
        self.rail_on = tk.BooleanVar(value=c.rail_enabled)
        ttk.Checkbutton(r, text="Check the gaps (refuse / stop any move that makes a gap "
                                "smaller than the minimum)",
                        variable=self.rail_on).grid(row=0, column=0, columnspan=9, sticky="w")
        ttk.Label(r, text="[limit] -g0- [Linear 1] -g1- [Linear 2] -g2- [Linear 3] -g3- [limit]",
                  font=("Consolas", 9)).grid(row=1, column=0, columnspan=9, sticky="w",
                                             pady=(4, 4))
        ttk.Label(r, text="Gaps (mm)").grid(row=2, column=0, sticky="w")
        self.rail_g = []
        for k, name in enumerate(SixAxisController.RAIL_NAMES):
            ttk.Label(r, text=name, foreground=GRAY).grid(row=2, column=1 + 2 * k, padx=(8, 2))
            v = tk.StringVar(value=f"{c.rail_gaps[k]:g}")
            ttk.Entry(r, textvariable=v, width=8, justify="right").grid(row=2, column=2 + 2 * k)
            self.rail_g.append(v)
        ttk.Label(r, text="measured at Linear 1-3 =").grid(row=3, column=0, sticky="w",
                                                           pady=(4, 0))
        self.rail_r = []
        for k in range(3):
            v = tk.StringVar(value=f"{c.rail_ref[k]:g}")
            ttk.Entry(r, textvariable=v, width=8, justify="right").grid(
                row=3, column=2 + 2 * k, pady=(4, 0))
            self.rail_r.append(v)
        ttk.Label(r, text="mm").grid(row=3, column=7, sticky="w", pady=(4, 0))
        ttk.Button(r, text="Use current position", command=self._rail_here).grid(
            row=3, column=8, padx=6, pady=(4, 0))
        ttk.Label(r, text="Minimum gap (mm)").grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.rail_min = tk.StringVar(value=f"{c.rail_min_gap:g}")
        ttk.Entry(r, textvariable=self.rail_min, width=8, justify="right").grid(
            row=4, column=2, pady=(4, 0))
        ttk.Label(r, text="A positive move goes towards").grid(row=4, column=3, columnspan=3,
                                                               sticky="e", pady=(4, 0))
        self.rail_dir = tk.StringVar(value="Linear 3 / right limit" if c.rail_dir > 0
                                     else "Linear 1 / left limit")
        ttk.Combobox(r, textvariable=self.rail_dir, state="readonly", width=20,
                     values=["Linear 3 / right limit", "Linear 1 / left limit"]).grid(
            row=4, column=6, columnspan=3, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(r, foreground=GRAY, justify="left", text=(
            "Measure the four distances with the carriages standing still, enter them and "
            "press 'Use current position'\n(or type the Linear 1-3 positions they were "
            "measured at). Calibrate and offset changes keep the reference automatically.")
        ).grid(row=5, column=0, columnspan=9, sticky="w", pady=(4, 0))

    def _rail_here(self):
        if not self.app.ctrl.connected or any(v is None for v in self.app.pos[:3]):
            messagebox.showwarning("Rail", "Connect first: the current Linear 1-3 positions "
                                           "are not known.", parent=self.win)
            return
        for v, p in zip(self.rail_r, self.app.pos[:3]):
            v.set(f"{p:.3f}")

    def save(self):
        try:
            axes = []
            for i, row in enumerate(self.vars):
                old = self.app.cfg.axes[i]
                a = AxisConfig(
                    name=row["name"].get().strip() or old.name, kind=old.kind,
                    port=row["port"].get().strip(), slave=int(row["slave"].get()),
                    baud=int(row["baud"].get()), parity=row["parity"].get(),
                    per_rev=float(row["per_rev"].get()), ratio=float(row["ratio"].get()),
                    sign=1 if float(row["sign"].get()) >= 0 else -1,
                    offset=float(row["offset"].get()), max_speed=float(row["max_speed"].get()),
                    min=float(row["min"].get()), max=float(row["max"].get()),
                    enabled=bool(row["enabled"].get()))
                if a.per_rev <= 0 or a.ratio <= 0 or a.max_speed <= 0 or a.min >= a.max:
                    raise ValueError(f"{a.name}: Units/rev, Lead/Gear and Max speed must be "
                                     "> 0, and Min < Max")
                axes.append(a)
            g = {k: float(v.get()) for k, v in self.gvars.items()}
            if g["accel_time_s"] < 0 or g["sync_tol"] <= 0:
                raise ValueError("Acceleration time must be >= 0 and sync tolerance > 0")
            rail_g = [float(v.get()) for v in self.rail_g]
            rail_r = [float(v.get()) for v in self.rail_r]
            rail_min = float(self.rail_min.get())
            if rail_min < 0 or any(v < 0 for v in rail_g):
                raise ValueError("Rail gaps and the minimum gap must be >= 0")
        except ValueError as e:
            messagebox.showerror("Settings", str(e) or "Invalid number.", parent=self.win)
            return
        cfg = self.app.cfg
        reconnect = self.app.ctrl.connected and any(
            (a.port, a.slave, a.baud, a.parity, a.enabled) !=
            (o.port, o.slave, o.baud, o.parity, o.enabled) for a, o in zip(axes, cfg.axes))
        # a changed offset / sign / scale of a linear axis moves its position scale:
        # convert the rail reference so it still means the same physical place
        for i in range(3):
            rail_r[i] = axes[i].to_pos(cfg.axes[i].to_units(rail_r[i]))
        cfg.axes[:] = axes
        cfg.rail_enabled = self.rail_on.get()
        cfg.rail_gaps = rail_g
        cfg.rail_ref = rail_r
        cfg.rail_min_gap = rail_min
        cfg.rail_dir = 1 if self.rail_dir.get().startswith("Linear 3") else -1
        for k, v in g.items():
            setattr(cfg, k, v)
        cfg.servo_broadcast = self.bcast.get()
        cfg.shortest_rotation = self.shortest.get()
        self.app.ctrl.update_config(axes)
        cfg.save(CONFIG)
        self.app._refresh_axis_labels()
        self.app.log(f"settings saved to {CONFIG}")
        if reconnect:
            messagebox.showinfo("Settings", "Port / slave settings changed - reconnect.",
                                parent=self.win)
        self.win.destroy()


def main():
    root = tk.Tk()
    MotorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
