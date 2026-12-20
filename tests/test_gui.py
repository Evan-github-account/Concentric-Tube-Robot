"""Smoke test of the simulator window: builds every tab and redraws (needs a display)."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class GuiSmoke(unittest.TestCase):
    def test_build_all_tabs(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(f"no display: {e}")
        from core import parallel
        from gui.app import App
        try:
            # no worker processes, and nothing written to data/ by the test
            with mock.patch.object(parallel, "warm_up"), \
                    mock.patch("gui.tabs.insertion.ctr_insert.Channel.save", create=True):
                app = App(root)
                root.update()
                self.assertEqual(app.nb.index("end"), 8)
                for i in range(8):
                    app.nb.select(i)
                    root.update()
                app.go_home()
                app.fit_view()
                app.preview_path()
                app.ins_load_preset(apply=False)
                app.redraw()
                self._check_tasks(root, app)
        finally:
            root.destroy()
            parallel.shutdown()

    def _check_tasks(self, root, app):
        """The shared task flow (gui/tasks.py): buttons, one task at a time, Stop."""
        import time
        from tkinter import messagebox

        def states(kind):
            return {str(b.cget("state")) for b, k in app._action_buttons if k == kind}

        def wait():
            t = time.time()
            while app.task is not None and time.time() - t < 120:
                root.update()
                time.sleep(0.02)

        self.assertEqual((states("run"), states("stop")), ({"normal"}, {"disabled"}))
        app.n_pts[0].set("6")
        app.run_traj()
        self.assertIsNotNone(app.task)
        self.assertEqual((states("run"), states("stop")), ({"disabled"}, {"normal"}))
        with mock.patch.object(messagebox, "showinfo") as info:
            app.compute_ws()                       # refused while a task runs
            info.assert_called_once()
        wait()
        self.assertEqual(len(app.traj_results), 6)
        self.assertEqual((states("run"), states("stop")), ({"normal"}, {"disabled"}))
        app.n_pts[0].set("200")
        app.run_traj()
        app.stop_task()
        wait()
        self.assertLess(len(app.traj_results), 200)
        self.assertIn("stopped", app.status.get())


if __name__ == "__main__":
    unittest.main()
