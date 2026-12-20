# Concentric Tube Robot - 3 Tubes / 6 DOF Kinematics

Double-click **`run.bat`**. The first run creates `.venv` and installs the
requirements, then the GUI opens.

![Simulator: Tube Config tab and the 3D view with the loaded Cosserat model](docs/images/screenshot.png)

![Test bench: three tube carriages on linear stages, tip tracked by an OptiTrack motion-capture system](data/Mechanical.png)

## Interface

One window: the tabs are on the left and the 3D view is on the right. Drag in
the 3D view to rotate it.

| Tab | What it does |
|---|---|
| **Tube Config** | Tube parameters: total length, curved length, curvature radius, OD, ID, Young's modulus. Press **Apply**; the values are saved to `data/tubes.json` and loaded again on the next start. |
| **Model** | Kinematic model: Cosserat load-free (fast), or Cosserat with external loads: gravity (mounting preset or any vector in the base frame), tube density, tip force and tip moment. Saved to `data/model.json`. Used by all tabs; the tip shift caused by the loads is shown under the plot. |
| **Forward** | 3 translations + 3 rotations with sliders and - / + buttons (step in mm / deg, hold to repeat, rotations wrap at +-180 deg); tip position and direction shown below the plot. |
| **Inverse** | Target x y z, and optionally the tip direction (theta = angle from +z, phi = azimuth from +x). |
| **Trajectory** | Line (start, end, go and come back), square (center, side, tilt), circle (center, radius, tilt) or helix (bottom center, radius, pitch, turns, axis tilt); number of points; optional constant tip direction. **Run** solves and animates point by point; **Replay** and **Joint plot** show the result (incl. RMSE); **Clear** removes the trajectory; **Export motor CSV** saves the joint values as a sequence for the motor window (Multi-point sequence -> Load CSV). |
| **Insertion** | Insertion into a confined space you define (channel = centerline waypoints x y z + radius r, presets, CSV import); clearance of the whole robot to the wall (red crosses = contact); planner that inserts the robot along the channel from the retracted pose with follow-the-leader and centring as shape goals; **Compare deployment strategies** checks how well the tube design can do follow-the-leader. See *Insertion into a confined space* below. |
| **Workspace** | Random samples of the joint space (all 6 joints, or translations only); the reachable tip positions are shown as a point cloud colored by height, distance from the z-axis, tip angle or stability S, with a color bar showing the value scale (S: near-snap limit marked). **2D views** shows side and top projections. |

## Project layout

```
CTR/
├─ main.py              entry point (run.bat starts this)
├─ run.bat              one-click launcher (creates .venv, installs requirements)
├─ pack.bat             one-click packing -> ..\CTR_YYYYMMDD_HHMM.zip (no .venv /
│                       caches / logs; edit the lists at the top of pack.py)
├─ requirements.txt
├─ core/                kinematics
│   ├─ ctr_model.py     forward kinematics: torsionally compliant Cosserat-rod model
│   │                   (Rucker 2010 / Dupont 2010), shooting method, numba RK4,
│   │                   elastic-stability measure and design check
│   ├─ ctr_ik.py        inverse kinematics: bounded least squares on the full model,
│   │                   joint limits enforced exactly, direction / orientation,
│   │                   stability constraint, trajectory step with continuation
│   ├─ ctr_insert.py    confined-space insertion: channel, clearance, follow-the-leader
│   │                   deviation, deployment strategies, insertion planner
│   ├─ ctr_datagen.py   training-data and workspace sampling, run on all CPU cores
│   └─ parallel.py      shared pool of worker processes
├─ neural/
│   └─ ctr_nn.py        neural-network forward model, data generation, training,
│                       batched neural IK
├─ gui/
│   └─ app.py           Tkinter interface (all tabs and the 3D view)
├─ motor_ui.py          entry point of the motor control window (run_motor.bat)
├─ run_motor.bat        one-click launcher of the motor control window
├─ motor/               actuator control, independent of the simulator (needs pyserial)
│   ├─ ui.py            6-axis motor control window
│   ├─ robot.py         6-axis synchronized controller (no GUI, no robot model)
│   ├─ modbus_rtu.py    shared Modbus RTU master (CRC, framing, retries)
│   ├─ minas_a6.py      Panasonic MINAS A6SG / A6SF servo (block operation)
│   ├─ excd5014m.py     Extion EXCD5014M 5-phase stepper controller
│   └─ *.pdf            the protocol documents the clients are based on
└─ data/
    ├─ tubes.json       saved tube parameters (written by Tube Config -> Apply)
    ├─ channel.json     the last applied channel (written by Insertion -> Apply)
    ├─ nn_model.pt      trained network (written by Neural -> Train / Save)
    └─ motors.json      motor settings (written by the motor control window)
```

Using the modules without the GUI (run from the project folder):

```python
from core.ctr_model import ConcentricTubeRobot
from core.ctr_ik import inverse_kinematics
robot = ConcentricTubeRobot()
res = inverse_kinematics(robot, [0.02, -0.04, 0.17])
```

## Neural network (Neural tab, `neural/ctr_nn.py`)

1. **Generate data** with the Cosserat model (cold-started so each joint vector
   has one label; near-snap samples can be excluded). Runs on all CPU cores
   (Settings... > Parallel computing; 0 = all logical cores but one, 1 = off).
   The samples depend only on the seed, not on the number of processes.
   The Workspace tab uses the same process pool.
   **Import CSV / Export CSV** load or save samples (generated data is otherwise
   kept in memory only). When data already exists you can add to it or replace it,
   so simulated and measured samples can be mixed. Format (header required, any
   column order, `,` `;` or tab separated):

   ```
   beta1_mm,beta2_mm,beta3_mm,alpha1_deg,alpha2_deg,alpha3_deg,x_mm,y_mm,z_mm,dx,dy,dz,S
   ```

   Units and sign conventions are the same as in the Forward tab (tube 1 = inner),
   and x y z must be in the robot base frame. `dx dy dz S` are optional: for
   measured data, give only the first 9 columns. Missing values are left out of
   the loss, and the neural IK then ignores direction / stability (Neural + refine
   still applies them with the physics model).
2. **Train** an MLP forward model (default 3 x 256, SiLU, Adam + cosine LR):
   * inputs: translations (box parameters, normalised) and sin/cos of the
     *relative* rotations alpha2-alpha1, alpha3-alpha1;
   * outputs: tip position, tip direction, stability S, in the frame rotated by
     -alpha1, rotated back analytically (rigid-rotation symmetry is built in).
   The trained network is saved to `data/nn_model.pt` and loaded at start-up if it
   matches the current tube parameters.
3. **Neural IK**: batched Levenberg-Marquardt on the network from 48 starting
   points; the solution closest to the current configuration is chosen.
   "Neural + refine" polishes it with the physical model (and falls back to the
   physics IK with restarts if needed), so its error is that of the physics model.
4. **Settings...** (Network box) opens a dialog for all parameters, saved to
   `data/nn_settings.json`: data seed; hidden units, layers, activation (SiLU, Tanh,
   GELU, Softplus); epochs, batch size, learning rate, final LR ratio, weight decay,
   validation fraction, loss weights (position / direction / S), training seed;
   neural IK starting points (single target / trajectory), LM iterations,
   regularisation, direction weight, refine tolerance. **Defaults** restores them.
5. **Benchmark** compares FK speed/accuracy and IK time/error of the three
   solvers. Inverse and Trajectory tabs have an "IK solver" selector.

## Motor control (`run_motor.bat`, separate from the simulator)

3 stepper linear axes (EXCD5014M + slide) and 3 servo rotary axes (MINAS A6 +
hollow reducer) in one window. Tick **Simulation** to try it without hardware.

* **Settings**: port / slave / baud / parity per axis, units per rev and lead (mm/rev)
  or reducer ratio, direction sign, offset, max speed, soft limits; the common
  acceleration time and the sync tolerances. Saved to `data/motors.json`.
* **6-axis synchronized moves** (targets, jog, waypoint CSV):
  1. one trapezoidal profile for all axes (same total time and acceleration time, each
     axis scaled to its distance), so all six move along one straight line and
     arrive together;
  2. each drive is loaded first (target, speed, acceleration derived from the common
     profile), then all are started together: the servos with one broadcast frame,
     the steppers right after it, different ports in parallel;
  3. while moving, the sync error (how far the axes are apart from the common
     profile, in mm / deg) is shown, and every axis stops if it is above the
     tolerance, if a soft limit is exceeded or on a drive alarm.
  The acceleration time is adjusted so that every drive can follow it (stepper slope
  limits, servo accel range); the move report says when this happens.
* **Multi-point sequence** (tab under the motion panel): a table of points, each run
  as one 6-axis synchronized move, stopping at every point.
  * add points with **Teach** (current position) or **Add targets as point**; edit
    with **Point -> targets** (or double-click) and **Update point from targets**;
    Up / Down / Delete / Clear all;
  * per point: speed % (empty = the global speed) and dwell time; empty axis
    cells = keep that axis;
  * **Run sequence**, **Run from selected**, **Go to selected**; repeat count
    (0 = until STOP ALL); the running point is highlighted;
  * the whole sequence is checked against the limits before the first move;
  * **Save CSV / Load CSV**: columns `beta1_mm ... alpha3_deg, speed_pct, dwell_s`.
* **Command interlock**: a move, jog or home is only sent if the previous command
  finished without error and really ended at its target, and every axis answers,
  is not busy, has no alarm and is energised (servo ON, stepper hold = 0).
  A failed or stopped command puts the controller in FAULT (red banner); new
  commands are refused until **Reset** (clears drive alarms, then re-checks).
  **Check ready** lists what currently blocks a command.
* **Rail gaps** (Settings -> Linear rail): the three linear carriages share one rail,
  `[limit] -g0- [Linear 1] -g1- [Linear 2] -g2- [Linear 3] -g3- [limit]`.
  Measure the four clear distances once, enter them, and press **Use current position**
  (or type the Linear 1-3 positions at which they were measured); choose which way a
  positive move goes and the minimum gap. The four gaps are then shown live under the
  axis table (red = below the minimum). Every target (move, jog, each sequence point)
  and every read-back during a move must keep all gaps >= the minimum. A gap that is
  already too small may only grow, so the carriages can be moved apart again.
  Calibrate and offset changes keep the reference.
* **Calibrate** defines the current position as the target values (offsets).
* **Record sample** appends the six positions and a measured tip x y z to
  `data/measured_samples.csv`, which the simulator's Neural tab can import.
  The waypoint and sample files use the columns `beta1_mm ... alpha3_deg`
  (linear 1-3, rotary 1-3).
* `robot.py` only does the control. An application can add its own limits through
  `SixAxisController.extra_check(positions)`.

## Motor drives (`motor/`)

Both clients can be used from Python or from the command line, run in the
project folder. The driver set-up you need first is described at the top of
each file.

```
python -m motor.minas_a6  --port COM3 --slave 1 --baud 115200 info
python -m motor.minas_a6  --port COM3 servo on
python -m motor.minas_a6  --port COM3 rel 10000 --rpm 300
python -m motor.excd5014m --port COM4 --slave 1 status
python -m motor.excd5014m --port COM4 rel 1600
```

* **MINAS A6** (A6SG / A6SF only; A6SE has no Modbus): set Pr5.37 = 2 (RS485),
  Pr5.30 baud rate, Pr5.31 axis, Pr5.38 parity, and Pr6.28 = 1 (block operation
  by Modbus), then power-cycle the drive. Moves use block 255 and speed profile 15.
* **EXCD5014M**: 115200 8N1, station ID >= 1. Switch it to Modbus once in the ASCII
  terminal with `mbus=1,<id>`, then save.
* 32-bit word order: both documents leave it unclear, so call
  `check_word_order()` once after connecting (the command-line tools do this).

## Kinematic models (Model tab, `core/ctr_model.py`)

Rotation convention: at alpha_i = 0 the curved part of tube i bends toward +x; alpha rotates the bending direction counterclockwise about +z (90 deg -> +y, 180 deg -> -x, 270 deg -> -y). Set by `ZERO_BEND_DEG = 0` in `core/ctr_model.py` (e.g. 90 makes 0 deg point to +y). Networks saved under another convention are rejected and must be retrained.

| Model | Equations | Speed |
|---|---|---|
| Cosserat load-free | bending from the precurvatures, torsion ODE per tube; n shooting unknowns (base torsions) | ~1 ms per FK |
| Cosserat with loads | additionally internal force n and moment m (base frame): n' = -f, m' = -p' x n, bending from (R^T m)_xy + precurvatures; n + 5 unknowns (base torsions, base force, base bending moment) | ~2-3 ms per FK, IK ~2.5x slower |

```python
from core.ctr_model import ConcentricTubeRobot, Loads
robot = ConcentricTubeRobot(loads=Loads(gravity=(0, -9.81, 0), tip_force=(0, 0, 0)))
```

* Base frame: z = insertion direction at the base plate. Gravity acts on all tubes
  (density x cross-section); the tip load acts at the distal end of tube 1.
* The loaded solution is found by continuation from the load-free one, so both
  models stay on the same equilibrium branch. With zero loads the two models give
  the same result (tested on random poses: < 1e-9 mm).
* Checked against beam theory (straight tube: gravity sag, tip force, tip moment).
* Stability S under loads = det of the full shooting Jacobian (equal to the
  load-free S at zero load).

<p align="center"><img src="paper/figures/schematic.png" width="360" alt="Robot schematic: base frame, carriages (translation beta_i, rotation alpha_i), arc length s, gravity and tip load"></p>

*Robot schematic: carriages translate (beta_i) and rotate (alpha_i) each tube; gravity and the tip load act on the tubes.*

![Solver flowchart: warm start, load-free start, homotopy on the loads, fallbacks, then stability S](paper/figures/flowchart.png)

*How the loaded model is solved: warm start, then load-free start, then homotopy on the loads; the stable branch is kept.*

![Beam check: tip deflection of a straight tube vs tip force, Cosserat model against linear beam theory](paper/figures/beam_sweep.png)

![Load-free vs gravity shapes for three poses, with the tip shift](paper/figures/shapes.png)

![Tip deviation caused by gravity: histogram, vs robot length, and vs mounting angle](paper/figures/gravity_hist.png)

![Median and 5-95 % tip deviation vs mounting angle](paper/figures/mounting.png)

![Workspace samples colored by tip deviation under gravity, side and top views](paper/figures/workspace.png)

* A trained network stores the model it was trained with. With gravity across the
  base z axis, the rotational symmetry no longer holds, so the network then also takes
  alpha1 as input.

## Insertion into a confined space (Insertion tab, `core/ctr_insert.py`)

**Presets.** *Demo 3D (verified)* (the default) is a spatial 4-arc channel: the bending
plane turns 60 deg about the channel axis at every arc (a helix-like 3D curve), arc radii
170 / 130 / 120 / 110 mm, total turning 105 deg, 243 mm long, channel radius 12 mm.
Verified with the tubes in `data/tubes.json`: **Plan** with the default settings inserts
it completely (80/80 poses OK, no wall contact, clearance >= 5.6 mm, ~35 s). After
changing the tubes it may no longer fit. The other presets (single bend, S-curve, 3D
bend, straight) use the radius entry; with the current tubes the S-curve and the
straight channel need the rigid-wall mode.

**Channel.** Waypoints `x y z r` in mm, in the robot base frame (z = insertion
direction, the base plate is at the origin), one per line; r is the channel radius at
that waypoint (linear in between; three values = the preset radius). The centerline is a
spline through the waypoints (untick *Smooth* for straight segments). **Import CSV**
reads the same columns (header optional, `,` `;` tab or space separated) or a saved
`.json`; **Save as** writes CSV or JSON. The applied channel is kept in
`data/channel.json`.

**Editing waypoints with the mouse.** Tick *Edit waypoints with the mouse*: the view
switches to *2D views*, zoomed onto the channel, with numbered waypoints.

* 2D views: **left click** on empty space adds a waypoint into the nearest segment (the
  coordinate hidden in that view and the radius are interpolated from the segment;
  clicking beyond the last / before the first waypoint extends the channel);
  **drag** a waypoint to move it in that view's plane; **right click** deletes it;
  the **mouse wheel** zooms about the mouse (kept until the next Apply).
* 3D view: **click** a waypoint to select it, **right click** deletes it (left-drag
  still rotates the view).
* **Delete selected** (or the Delete key in the 2D view), **Undo** (50 steps). The
  selected waypoint is highlighted in the text box. Every edit is applied and saved at
  once; the radius of a single waypoint is changed in the text box.

Points behind the entrance (first waypoint) or beyond the exit
(last waypoint) are outside the channel and are not checked.

**Clearance** = channel radius - distance to the centerline - outer radius of the
outermost tube at that point. It is computed along the whole backbone for every pose
and shown under the plot; red crosses mark points where it is below 0 (the tube cuts
the wall).

**Follow-the-leader (FTL) deviation** = how far the body is from the curve the tip has
already swept (the start backbone + the tip path). 0 mm = the body follows the tip
exactly, like a train on its track.

**Planner.** The tip follows the centerline from the retracted pose (every tube at the
base plate, current rotations) or from the current pose, down to the insertion depth,
in the given number of steps. Each step is a bounded least-squares problem on the full
model (joint limits exact):

* tip on the centerline (weight 5, mm);
* clearance >= safety margin at every backbone point (weight 20; a margin of 0 allows
  touching, but contact forces are not modelled, so the shape is then the free one);
* shape goals: keep the body centred, and follow-the-leader (the two weights);
* optional S >= x (no snapping), and a pull toward the previous pose.

A pose is OK when the tip is within 0.5 mm of the centerline, no backbone point
touches the wall, **and the joint-space move from the previous pose** (the straight line
the motors follow) does not touch it either. A failed step is split in half; then
the shape weights are relaxed; then other tube rotations are tried. When the tip still
cannot advance, the planner goes back 5 steps and tries other rotation branches (3
times) and then reports *STALLED* with the depth reached. More steps = smaller moves,
which helps in tight channels. **Export motor CSV** writes the start pose + all poses
for the motor window, with the clearance / FTL columns for reference.

**Wall-guided insertion (rigid wall).** Tick *Rigid wall: contact forces* in the channel
box. The robot may then touch the channel wall and is guided (bent) by it, so it can
also go through channels its own curvature does not fit (e.g. straight or S-shaped).
The model is then the full Cosserat model with an extra distributed force: wherever a
tube surface lies outside the channel, the wall pushes it back toward the centerline,
f = k * penetration, with k = (sum EI of the tubes there) / l0^4 (frictionless; the
force fades out over 2 mm past the entrance and the exit). l0 (default 10 mm) is the
wall model length: the wall is very stiff but not perfectly rigid, the model penetration
is about (curvature mismatch) x l0^2, typically 0.5-2 mm; a smaller l0 gives less
penetration but is harder to solve. Contact states depend on the path, so the model
follows the motion from the last solved pose in small joint steps (quasi-static) when
needed. All views (Forward sliders, replay) use this model while the option is on; the
info line under the plot shows the total contact force, the number of touching points
and contact regions, the penetration, the resultant force on the robot [Fx, Fy, Fz] and
the peak force per length.

* **Force arrows**: every contact region gets an orange arrow in the 3D and 2D views,
  pointing along the wall force and ending at the force-weighted contact centre, labelled
  with its resultant (N); its length grows with the force (1-3 x the channel radius).
  In a 2D view where the force points along the viewing direction a dot is drawn instead.
* **Contact plot** (button next to *Rigid wall*): the contact force per unit length
  (N/mm) and the model penetration along the backbone of the current pose, with the
  tube ends marked and every contact region listed (s range, |F|, peak).

The planner in wall-guided mode: the tip has to reach each depth along the channel (it
may be pushed off the centerline: weak preference for the centre), contact is allowed,
the safety margin, centring weight and snap check are not used; a pose (and every move
to it) fails if the model does not converge, the penetration exceeds 3 mm, or the total
contact force exceeds *max contact force* (empty = no limit). The summary, joint plot
and motor CSV then show the contact force (`contact_force_N`). Friction is not modelled,
so real insertion forces will be higher; with a limit on the contact force the planner
prefers poses that press less on the wall.

**Compare deployment strategies** runs three ways of reaching the same final pose
(tube i sticks out *Extension i* beyond the next tube): outer tube first
(telescoping), all together, inner tube first. It plots the FTL deviation (and, with a
channel, the clearance) against the insertion depth. Large values mean the tube design
itself cannot follow-the-leader well, whatever the planner does: change the curvature,
curved lengths or stiffness ratio in Tube Config.

Limits: the channel is a tube around a centerline (no arbitrary meshes yet); contact
is frictionless and the wall slightly compliant (see l0); no friction or clearance
between the tubes; the plan is open loop.

## Elastic stability (snapping)

* **Stability measure** S = det(d u_z(tube ends) / d u_z(base)), computed from the
  shooting Jacobian at every forward-kinematics call (shown under the plot).
  S = 1 for non-interacting tubes, S > 0 stable, S -> 0 just before a snap,
  S < 0 unstable. `S < 0.5` is flagged as "near snap" (`STABILITY_WARN` in
  `core/ctr_model.py`). For two tubes S reproduces the analytic limits
  lambda < pi/2 and (Ls/L) * lambda * tan(lambda) < 1.
* **Design check** (Tube Config): worst-case index for every tube pair; a pair
  can never snap if the index is < 1.
* **Avoidance** (Inverse, Trajectory): "Avoid near-snap configurations, S >= x"
  adds the constraint S >= x to the IK.
* **Workspace**: "Color by -> Stability S" shows where the near-snap regions are.
* If Newton converges to an unstable equilibrium (S < 0), the forward kinematics
  searches for the stable solution that a real robot would settle into.

![Stability S and tip deviation while tube 2 rotates through a snap, load-free and with gravity](paper/figures/stability_sweep.png)

## Notes

* Joint limits: tube bases cannot pass each other, and an inner tube always
  extends at least as far as the tube around it.
* Constraining the tip direction makes the reachable workspace much smaller.
* No friction or clearance between the tubes is modelled. External loads
  (gravity, tip load) are only included with the "with external loads" model.
