"""
Concentric Tube Robot (3 tubes, 6 DOF) - single-window GUI

Tabs (left)                                     3D view (right, shared)
  Tube Config - tube parameters (saved to data/tubes.json) + snapping design check
  Model       - load-free Cosserat model, or full Cosserat model with gravity and a
                tip load (saved to data/model.json)
  Forward     - 3 translations + 3 rotations
  Inverse     - target position, optional tip direction
  Trajectory  - line / square / circle / helix, optional constant tip direction
  Insertion   - user-defined confined space (channel), clearance, follow-the-leader
                insertion planning, deployment-strategy check
  Workspace   - reachable tip positions (point cloud), incl. stability map
  Neural      - neural-network FK (trained on the Cosserat model) and neural IK
The stability measure S of the current configuration is shown under the plot.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from core import parallel as ctr_parallel
from core.ctr_model import ConcentricTubeRobot
from gui.common import load_model_config, load_nn_settings, load_tubes, loads_from_config
from gui.tabs.forward import ForwardTab
from gui.tabs.insertion import InsertionTab
from gui.tabs.inverse import InverseTab
from gui.tabs.model import ModelTab
from gui.tabs.neural import NeuralTab
from gui.tabs.trajectory import TrajectoryTab
from gui.tabs.tubes import TubesTab
from gui.tabs.view import PlotView
from gui.tabs.workspace import WorkspaceTab
from gui.tasks import TaskMixin


class App(TaskMixin, TubesTab, ModelTab, ForwardTab, InverseTab, TrajectoryTab,
          InsertionTab, WorkspaceTab, NeuralTab, PlotView):
    """The main window: each tab is a mixin in gui/tabs/, the 3D view is PlotView;
    the rules all tabs share (tasks, action rows, layout) are in gui/tasks.py."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self._task_setup()
        root.title("Concentric Tube Robot - 3 tubes / 6 DOF")
        self.model_cfg = load_model_config()
        self.model = ConcentricTubeRobot(load_tubes(), loads=loads_from_config(self.model_cfg))
        self.model_free = ConcentricTubeRobot(self.model.tubes)   # for the load effect
        self.nn_cfg = load_nn_settings()
        ctr_parallel.set_workers(self.nn_cfg["cpu_workers"])
        ctr_parallel.warm_up()     # start the worker processes in the background now
        self.q = self.model.home()
        self.target = None        # IK target position (m)
        self.target_dir = None    # IK target direction (unit vector)
        self.path = None          # trajectory target points (N,3) m
        self.traced = []          # traced tip positions (m)
        self.traj_results = []    # list of IKResult
        self.traj_dirs = None
        self.ws_pts = None        # workspace samples (N,3) mm
        self.ws_val = None        # colour values of the samples
        self.ws_theta = self.ws_S = None
        self.traj_smin_val = None
        self.nn_ds = None          # neural dataset
        self.nn_net = None
        self.nn_robot = None
        self.nn_report = None
        self.ws_scatter = None
        self.channel = None        # confined space (ctr_insert.Channel)
        self.model_wall = None     # model with the rigid channel wall (wall-guided mode)
        self._chan_wall = None     # its wireframe (mm)
        self.ins_results = []      # planned insertion (list of InsertStep)
        self.ins_q0 = None
        self._wp_sel = None        # selected waypoint index
        self._wp_drag = None       # waypoint being dragged in a 2D view
        self._wp_undo = []         # previous waypoint arrays (mm)
        self._ax2d = []            # (axes, i, j) of the 2D views
        self._zoom2d = {}          # (i, j) -> (xlim, ylim) set with the mouse wheel

        left = ttk.Frame(root, padding=6)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(root, padding=4)
        right.grid(row=0, column=1, sticky="nsew")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.nb = ttk.Notebook(left)
        self.nb.pack(fill="both", expand=True)
        self._build_tube_tab()
        self._build_model_tab()
        self._build_fk_tab()
        self._build_ik_tab()
        self._build_traj_tab()
        self._build_ins_tab()
        self._build_ws_tab()
        self._build_nn_tab()
        self._build_plot(right)

        self._update_slider_ranges()
        self._set_sliders(self.q)
        self._traj_defaults()
        self.redraw()
        self._nn_try_load(quiet=True)

    def _tab(self, title):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text=title)
        return f



def main():
    root = tk.Tk()
    App(root)
    try:
        root.mainloop()
    finally:
        ctr_parallel.shutdown()


if __name__ == "__main__":
    main()
