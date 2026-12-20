"""Forward tab: 3 translations + 3 rotations with sliders."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np

from core.ctr_model import STABILITY_WARN
from gui.common import COLORS, MM


class ForwardTab:
    """Mixin of gui.app.App (uses the shared state set up in App.__init__)."""

    # ======================= 2. forward kinematics =======================
    def _build_fk_tab(self):
        box = self._tab(" Forward ")
        self.scales = []
        for i in range(6):
            lin = i < 3
            tk.Label(box, text=(f"Translation {i + 1} (mm)" if lin
                                else f"Rotation {i - 2} (deg)"),
                     fg=COLORS[i % 3]).grid(row=i, column=0, sticky="w")
            s = tk.Scale(box, orient="horizontal", length=220, resolution=0.1,
                         command=self.on_slider)
            if not lin:
                s.configure(from_=-180, to=180)
            # - / + buttons; holding a button repeats the step
            for col, sign, txt in ((1, -1, "\u2212"), (3, 1, "+")):
                tk.Button(box, text=txt, width=2, repeatdelay=400, repeatinterval=80,
                          command=lambda i=i, sg=sign: self.jog_joint(i, sg)).grid(
                    row=i, column=col, padx=1, sticky="s", pady=(0, 2))
            s.grid(row=i, column=2)
            self.scales.append(s)
        st = ttk.Frame(box)
        st.grid(row=6, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Label(st, text="Step  translation (mm)").pack(side="left")
        self.fk_step_mm = tk.StringVar(value="1")
        ttk.Entry(st, textvariable=self.fk_step_mm, width=5, justify="right").pack(
            side="left", padx=(2, 10))
        ttk.Label(st, text="rotation (deg)").pack(side="left")
        self.fk_step_deg = tk.StringVar(value="5")
        ttk.Entry(st, textvariable=self.fk_step_deg, width=5, justify="right").pack(
            side="left", padx=2)
        self._actions(box, 7, [("Home", self.go_home)])
        self._help(box, 8, "Translation = position of each tube's base (<= 0).\n"
                           "Tubes cannot collide; limits are enforced automatically.\n"
                           "- / + move one joint by the step (hold to repeat).\n\n"
                           "Stability S (under the plot): S < 0 unstable,\n"
                           f"S < {STABILITY_WARN:g} close to snapping. Try overlapping the curved\n"
                           "parts of tubes 1 and 2 and rotating tube 2 past 180 deg.")

    def jog_joint(self, i, sign):
        """Move joint i by one step (sign +-1); rotations wrap at +-180 deg."""
        try:
            step = abs(float(self.fk_step_mm.get() if i < 3 else self.fk_step_deg.get()))
        except ValueError:
            self.status.set("Step must be a number.")
            return
        step = max(step, 0.1)              # slider resolution
        q = self.q.copy()
        if i < 3:
            q[i] += sign * step / MM
        else:
            q[i] = (q[i] + sign * math.radians(step) + math.pi) % (2 * math.pi) - math.pi
        qp = self.model.project(q)
        if np.allclose(qp, self.q):
            self.status.set(f"{'Translation' if i < 3 else 'Rotation'} "
                            f"{i % 3 + 1}: at the limit.")
            return
        self.q = qp
        self._set_sliders(qp)
        self.redraw()

    def _update_slider_ranges(self):
        for i in range(3):
            lo = (self.model.min_exposed - self.model.L[i]) * MM
            self.scales[i].configure(from_=round(lo, 1), to=0.0)

    def _display_values(self, q):
        return np.round(np.concatenate([q[:3] * MM, np.degrees(q[3:])]), 1)

    def _set_sliders(self, q):
        for s, v in zip(self.scales, self._display_values(q)):
            s.set(v)

    def on_slider(self, _=None):
        vals = np.array([s.get() for s in self.scales], float)
        if np.allclose(vals, self._display_values(self.q), atol=0.051):
            return  # programmatic update, nothing changed
        q = np.concatenate([vals[:3] / MM, np.radians(vals[3:])])
        qp = self.model.project(q)
        self.q = qp
        if not np.allclose(qp, q):
            self._set_sliders(qp)
        self.redraw()

    def go_home(self):
        self.q = self.model.home()
        self._set_sliders(self.q)
        self.redraw()
