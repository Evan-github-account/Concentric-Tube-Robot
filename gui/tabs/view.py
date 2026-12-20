"""The shared 3D view (right side) and the 2D views: scene, zoom, load / force arrows, redraw."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core import ctr_insert
from core.ctr_ik import angles_from_direction
from core.ctr_model import stability_label
from gui.common import COLORS, GRAY, MM, STAB_COLORS, TIP_AXIS_COLORS, TUBE_NAMES, TUBE_STYLE


class PlotView:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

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
