"""Neural tab: training data, network training, neural IK, benchmark."""
from __future__ import annotations

import json
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core import parallel as ctr_parallel
from core.ctr_ik import inverse_kinematics
from core.ctr_model import STABILITY_WARN
from gui.common import (
    DATA_DIR,
    GRAY,
    MM,
    NN_DEFAULTS,
    NN_FILE,
    NN_SETTINGS_FILE,
    NN_SETTINGS_SPEC,
    SOLVERS,
    entry_row,
)
from neural import ctr_nn
from neural.ctr_nn import neural_ik


class NeuralTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= neural network =======================
    def _build_nn_tab(self):
        box = self._tab(" Neural ")
        self._nn_task = None
        d = ttk.LabelFrame(box, text=" 1. Training data (from the Cosserat model) ", padding=6)
        d.grid(row=0, column=0, sticky="ew")
        self.nn_n = entry_row(d, 0, "Samples", (50000,))
        self.nn_excl = tk.BooleanVar(value=True)
        ttk.Checkbutton(d, text=f"Exclude near-snap samples (S < {STABILITY_WARN:g})",
                        variable=self.nn_excl).grid(row=1, column=0, columnspan=4, sticky="w")
        self._actions(d, 2, [("\u25b6 Generate", self.nn_generate), ("\u25a0 Stop", None),
                             ("Import CSV...", self.nn_import),
                             ("Export CSV...", self.nn_export), ("Clear", self.nn_clear_data)])
        self.nn_data_info = self._result(d, 3)
        self.nn_data_info.set("No data.")

        t = ttk.LabelFrame(box, text=" 2. Network (MLP) ", padding=6)
        t.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.nn_cfg_info = tk.StringVar()
        ttk.Label(t, textvariable=self.nn_cfg_info, foreground=GRAY, justify="left").grid(
            row=0, column=0, columnspan=4, sticky="w")
        self._nn_cfg_refresh()
        self._actions(t, 1, [("\u25b6 Train", self.nn_train), ("\u25a0 Stop", None),
                             ("Settings...", self.nn_settings_dialog), ("Save", self.nn_save),
                             ("Load", self._nn_try_load)])
        self.nn_fig = Figure(figsize=(3.9, 1.9), dpi=90)
        self.nn_ax = self.nn_fig.add_subplot()
        self.nn_canvas = FigureCanvasTkAgg(self.nn_fig, master=t)
        self.nn_canvas.get_tk_widget().grid(row=2, column=0, columnspan=4, pady=(4, 0))
        self._nn_plot_loss([], [])
        self.nn_train_info = self._result(t, 3)
        self.nn_train_info.set("No network.")

        c = ttk.LabelFrame(box, text=" 3. Compare with the physical model ", padding=6)
        c.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self._actions(c, 0, [("\u25b6 Benchmark", self.nn_benchmark), ("\u25a0 Stop", None)])
        self.nn_bench_info = self._result(c, 1)
        self._help(box, 3, "Use the network in Inverse / Trajectory via 'IK solver'.\n"
                           "Settings... (also CPU processes for all computations) are\n"
                           "saved to data/nn_settings.json; Save writes data/nn_model.pt.")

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

    def _nn_report(self, text=None, **data):
        """Progress of the running neural task (callable from its thread)."""
        t = self._nn_task
        if t is not None:
            t.report(text, **data)

    def _nn_stopped(self) -> bool:
        t = self._nn_task
        return t is not None and t.stopped

    def _nn_run(self, work, done, label, **data):
        """Run work() as a task (gui/tasks.py), plot the loss curve while it runs, then
        call done(result) unless it failed."""
        def progress(task):
            if "loss" in task.data:
                tr, va = task.data["loss"]
                self._nn_plot_loss(list(tr), list(va))

        def finish(task, result, err):
            self._nn_task = None
            if err is None:
                done(result)

        task = self.start_task(label, lambda task: work(), on_progress=progress,
                               on_done=finish, interval=300)
        if task is not None:
            self._nn_task = task
            task.data.update(data)

    def _nn_reset(self):
        self.nn_ds = self.nn_net = self.nn_robot = self.nn_report = None
        self.nn_data_info.set("No data.")
        self.nn_train_info.set("No network.")
        self._nn_cfg_refresh()
        self.nn_bench_info.set("")
        self._nn_plot_loss([], [])

    def nn_generate(self):
        if self.busy():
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
            self._nn_report(f"Generating data on {workers} CPU processes: "
                            f"{done}/{total}  ({dt:.0f} s{eta})")

        seed = self.nn_cfg["data_seed"]
        seed = int(t0) % 10000 if seed in ("", None) else int(seed)
        workers = ctr_parallel.workers()

        def work():
            return ctr_nn.generate_dataset(model, n, exclude_snap=excl, seed=seed,
                                           workers=workers, progress=prog,
                                           stop=self._nn_stopped)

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
        if self.busy():
            return
        self.nn_ds = None
        self.nn_data_info.set("No data.")

    def nn_import(self):
        if self.busy():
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
        if self.busy():
            return
        if self.nn_ds is None or len(self.nn_ds) < 100:
            messagebox.showinfo("Train", "Generate training data first.")
            return
        c = dict(self.nn_cfg)
        epochs = c["epochs"]
        net = ctr_nn.NeuralFK(self.model, c["hidden"], c["layers"],
                              activation=c["activation"])
        tr, va = [], []

        def prog(ep, l_tr, l_va):
            tr.append(l_tr)
            va.append(l_va)
            self._nn_report(f"Training: epoch {ep}/{epochs}  val loss {l_va:.2e}")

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
                                stop=self._nn_stopped)

        def done(rep_):
            self.nn_net, self.nn_report = net, rep_
            self.nn_robot = ctr_nn.NeuralRobot(self.model, net)
            self._nn_cfg_refresh()
            self._nn_plot_loss(rep_.train_loss, rep_.val_loss)
            self._nn_show_report(rep_.__dict__)
            self.nn_save(quiet=True)
            self.status.set("Training finished (saved to data/nn_model.pt).")

        self._nn_run(work, done, "Training", loss=(tr, va))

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
        if self.busy():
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
            self._nn_report("Benchmark: labelling 300 targets")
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
                    self._nn_report(f"Benchmark: {name} target {k + 1}/12")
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
