"""Insertion tab: user-defined channel, mouse editing of waypoints, insertion planner,
deployment strategies, contact plot."""
from __future__ import annotations

import math
import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core import ctr_insert
from core.ctr_model import Wall
from gui.common import (
    CHANNEL_FILE,
    COLORS,
    DATA_DIR,
    GRAY,
    MM,
    TUBE_NAMES,
    _wrap,
    entry_row,
    read_floats,
)


class InsertionTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= 5. insertion into a confined space =======================
    def _build_ins_tab(self):
        box = self._tab(" Insertion ")
        ch = ttk.LabelFrame(box, text=" Confined space (channel) ", padding=6)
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
        b = ttk.Button(f, text="Load", width=6, command=self.ins_load_preset)
        b.pack(side="left")
        self._action_buttons.append((b, "run"))
        ttk.Label(ch, text="Waypoints, one per line:  x  y  z  r  (mm)",
                  foreground=GRAY).grid(row=1, column=0, columnspan=4, sticky="w",
                                        pady=(4, 0))
        tf = ttk.Frame(ch)
        tf.grid(row=2, column=0, columnspan=4, sticky="ew")
        self.ins_text = tk.Text(tf, width=36, height=7, font=("Consolas", 9), wrap="none")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.ins_text.yview)
        self.ins_text.configure(yscrollcommand=sb.set)
        self.ins_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.ins_text.tag_configure("wpsel", background="#ffe08a")
        self.ins_smooth = tk.BooleanVar(value=True)
        ttk.Checkbutton(ch, text="Smooth (spline through the waypoints)",
                        variable=self.ins_smooth).grid(row=3, column=0, columnspan=4,
                                                       sticky="w")
        _, dirty, self._ins_clean = self._settings_actions(
            ch, 4, self.ins_apply_channel, self.ins_channel_defaults, [self.ins_smooth],
            extra=[("Import CSV...", self.ins_import_csv),
                   ("Save as...", self.ins_save_channel), ("Hide", self.ins_hide_channel)])
        self.ins_text.bind("<KeyRelease>", lambda e: dirty() if e.char or e.keysym in (
            "BackSpace", "Delete", "Return") else None)
        ef = ttk.Frame(ch)
        ef.grid(row=5, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.ins_edit = tk.BooleanVar(value=False)
        ttk.Checkbutton(ef, text="Edit waypoints with the mouse", variable=self.ins_edit,
                        command=self._ins_toggle_edit).pack(side="left")
        for txt, cmd in (("Undo", self.ins_undo), ("Delete selected", self.ins_delete_selected)):
            b = ttk.Button(ef, text=txt, command=cmd)
            b.pack(side="left", padx=(4, 0))
            self._action_buttons.append((b, "run"))
        rw = ttk.Frame(ch)
        rw.grid(row=6, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.ins_rigid = tk.BooleanVar(value=False)
        ttk.Checkbutton(rw, text="Rigid wall: contact forces (wall-guided)",
                        variable=self.ins_rigid,
                        command=self._ins_rigid_changed).pack(side="left")
        ttk.Label(rw, text=" l0 (mm)").pack(side="left")
        self.ins_l0 = tk.StringVar(value="10")
        e = ttk.Entry(rw, textvariable=self.ins_l0, width=4, justify="right")
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda _e: self._ins_rigid_changed())
        b = ttk.Button(rw, text="Contact plot", command=self.ins_contact_plot)
        b.pack(side="left", padx=(6, 0))
        self._action_buttons.append((b, "run"))

        pl = ttk.LabelFrame(box, text=" Insertion planner ", padding=6)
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
        self._actions(pl, 10, [("\u25b6 Plan", self.ins_plan), ("\u25a0 Stop", None),
                               ("Replay", self.ins_replay),
                               ("Joint plot", self.ins_joint_plot),
                               ("Export motor CSV...", self.ins_export),
                               ("Clear", self.ins_clear)])

        ft = ttk.LabelFrame(box, text=" Follow-the-leader check of the tube design ",
                            padding=6)
        ft.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self.ins_ext = entry_row(ft, 0, "Extension per tube 1/2/3 (mm)",
                                 tuple(round(v * MM, 1) for v in self.model.Lc), width=6)
        self._actions(ft, 1, [("\u25b6 Compare strategies", self.ins_ftl_compare),
                              ("\u25a0 Stop", None)])
        self.ins_result = self._result(box, 3)
        self._help(box, 4,
                   "Waypoints: x y z r in mm, base frame; r = channel radius\n"
                   "(3 values = the preset radius). Apply saves to data/channel.json.\n"
                   "Mouse editing - 2D views: left click = add (into the nearest\n"
                   "segment), drag = move, right click = delete, wheel = zoom;\n"
                   "3D view: click = select, right click = delete.\n"
                   "Rigid wall on: the robot may touch the wall and is guided by\n"
                   "it (all views and the planner use the contact model). l0 =\n"
                   "wall model length: smaller = stiffer wall, harder to solve.")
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
        self._ins_clean()          # the restored channel is the applied one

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
            return False
        if self.busy():
            return False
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
        if getattr(self, "_ins_clean", None) is not None:
            self._ins_clean()

    def ins_channel_defaults(self):
        """The default channel: the verified Demo 3D preset (then Apply)."""
        if self.busy():
            return False
        self.ins_preset.set(ctr_insert.PRESETS[0])
        self.ins_load_preset(apply=False)
        return self.ins_apply_channel()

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
        try:
            opt = self._ins_options()
            depth = float(self.ins_depth[0].get()) / MM
            n = int(float(self.ins_steps[0].get()))
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input", "Please check the planner fields.")
            return
        if self.busy():
            return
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
        tip0 = self.traced[0]
        prog = {"poses": []}

        def on_step(task, k, n_t, poses):
            # the list can get shorter after a backtrack: hand over a new list
            prog["poses"] = poses
            r = poses[-1] if poses else None
            task.report(f"target {k + 1}/{n_t}" + (
                f"  depth {r.state.s[-1] * MM:.1f} mm  clearance {r.min_clear * MM:.2f} mm"
                f"  FTL {r.ftl_dev * MM:.2f} mm" if r is not None else ""))

        def work(task):
            planner.run(q0, depth, n, stop=task.stop,
                        on_step=lambda k, n_t, poses: on_step(task, k, n_t, poses))

        def progress(task):
            poses = prog["poses"]
            self.ins_results = list(poses)
            self.traced = [tip0] + [r.state.tip_pos for r in poses]
            if poses:
                self.q = _wrap(poses[-1].q, model.n)
                self._set_sliders(self.q)
            self.redraw()

        def done(task, _res, _err):
            progress(task)
            self._ins_summary(task.elapsed)

        self.start_task("Insertion planning", work, on_progress=progress, on_done=done)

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

    def ins_replay(self):
        if not self.ins_results:
            messagebox.showinfo("Replay", "Plan an insertion first.")
            return
        self.path = self.traj_dirs = None
        self.traced = []
        poses = [self.ins_q0] + [r.q for r in self.ins_results]

        def show(q):
            self.q = _wrap(q, self.model.n)
            self.traced.append(self._disp_model().forward(self.q).tip_pos)
            self._set_sliders(self.q)
            self.redraw()

        self.start_animation("Replay", poses, show)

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
        if self.busy():
            return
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
        model, alpha, chan = self.model.clone(), self.q[self.model.n:].copy(), self.channel

        def work(task):
            prof = {}
            for k, s in enumerate(ctr_insert.DEPLOY_STRATEGIES):
                if task.stopped:
                    return None
                task.report(f"{s} ({k + 1}/{len(ctr_insert.DEPLOY_STRATEGIES)})")
                prof[s] = ctr_insert.ftl_profile(
                    model, ctr_insert.deployment_schedule(model, s, ext, alpha, 120), chan)
            return prof

        def done(task, prof, err):
            if prof:
                self._ins_ftl_show(prof)

        self.start_task("Deployment strategies", work, on_done=done)

    def _ins_ftl_show(self, prof):
        win = tk.Toplevel(self.root)
        win.title("Follow-the-leader: deployment strategies")
        rows = 2 if next(iter(prof.values()))["clear"] is not None else 1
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
