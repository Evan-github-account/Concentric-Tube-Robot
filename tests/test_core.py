"""Quick regression tests of the kinematics (no GUI, no hardware).

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import ctr_insert  # noqa: E402
from core.ctr_ik import inverse_kinematics  # noqa: E402
from core.ctr_model import ConcentricTubeRobot, Loads, default_tubes  # noqa: E402


def sample_pose(robot: ConcentricTubeRobot, seed: int) -> np.ndarray:
    """A random feasible joint vector (rotations in [-pi, pi))."""
    rng = np.random.default_rng(seed)
    lo, hi = robot.x_bounds()
    lo, hi = np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)
    return robot.x_to_q(rng.uniform(lo, hi))


class ForwardKinematics(unittest.TestCase):
    def setUp(self):
        self.robot = ConcentricTubeRobot(default_tubes())

    def test_home_converges(self):
        st = self.robot.forward(self.robot.home(), with_stability=True)
        self.assertTrue(st.converged)
        self.assertTrue(np.isfinite(st.stability))
        self.assertEqual(st.p.shape[1], 3)

    def test_zero_loads_equal_load_free(self):
        loaded = ConcentricTubeRobot(self.robot.tubes, loads=Loads(gravity=(0.0, 0.0, 0.0)))
        for seed in range(3):
            q = sample_pose(self.robot, seed)
            a = self.robot.forward(q).tip_pos
            b = loaded.forward(q).tip_pos
            self.assertLess(np.linalg.norm(a - b) * 1e3, 1e-6, f"seed {seed}")

    def test_gravity_moves_tip_along_gravity(self):
        g = ConcentricTubeRobot(self.robot.tubes, loads=Loads(gravity=(0.0, -9.81, 0.0)))
        q = self.robot.home()
        d = g.forward(q).tip_pos - self.robot.forward(q).tip_pos
        self.assertLess(d[1], 0.0)          # sags toward -y


class WallContact(unittest.TestCase):
    """Rigid channel wall (wall-guided insertion)."""

    def setUp(self):
        from core.ctr_model import Wall
        ch = ctr_insert.preset_channel("Straight", 3.0)
        self.robot = ConcentricTubeRobot(default_tubes(), wall=Wall(ch.C, ch.r, 10e-3))
        q0 = ctr_insert.retracted(self.robot, np.zeros(3))
        for k in range(1, 9):                  # quasi-static insertion into the channel
            q = q0.copy()
            q[:3] += 0.01 * k
            self.q = self.robot.project(q)
            self.st = self.robot.forward(self.q)
        self.assertTrue(self.st.converged)
        self.assertGreater(self.st.info["contact_force"], 0.0)   # touches the wall

    def test_warm_start_gives_the_same_pose(self):
        """The quasi-Newton warm start converges to the same solution as a cold one."""
        q = self.q.copy()
        q[3] += 0.02
        a = self.robot.forward(q)               # warm (Jacobian of the last pose)
        self.robot.forward(self.q)
        cold = self.robot.clone()
        cold._x_guess, cold._q_last = self.robot._x_guess.copy(), self.q.copy()
        b = cold.forward(q)                     # no Jacobian to start from
        self.assertTrue(a.converged and b.converged)
        self.assertLess(np.linalg.norm(a.tip_pos - b.tip_pos) * 1e3, 1e-6)

    def test_linearized_states_match_full_solves(self):
        h = 1e-6
        for j in (0, 2, 4):
            dq = np.zeros(6)
            dq[j] = h if j < 3 else 20 * h
            lin = self.robot.linearized_states(self.st, [self.q + dq])[0]
            self.robot.forward(self.q)
            full = self.robot.forward(self.q + dq)
            d_lin = lin.tip_pos - self.st.tip_pos
            d_full = full.tip_pos - self.st.tip_pos
            self.assertLess(np.linalg.norm(d_lin - d_full),
                            0.02 * np.linalg.norm(d_full) + 1e-12, f"joint {j}")


class InverseKinematics(unittest.TestCase):
    def test_reaches_a_reachable_target(self):
        robot = ConcentricTubeRobot(default_tubes())
        q_true = sample_pose(robot, 7)
        target = robot.forward(q_true).tip_pos
        res = inverse_kinematics(robot, target, q0=robot.home())
        self.assertTrue(res.success)
        self.assertLess(res.error * 1e3, 0.1)     # mm


class Insertion(unittest.TestCase):
    def test_presets_and_clearance(self):
        robot = ConcentricTubeRobot(default_tubes())
        st = robot.forward(robot.home())
        for name in ctr_insert.PRESETS:
            ch = ctr_insert.preset_channel(name, 5.0)
            self.assertGreaterEqual(len(ch.waypoints), 2, name)
            c = ctr_insert.clearance(robot, st, ch)
            self.assertEqual(len(c.clear), len(c.s))


if __name__ == "__main__":
    unittest.main()
