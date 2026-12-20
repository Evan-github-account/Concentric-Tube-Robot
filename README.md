# Concentric Tube Robot - 3 Tubes / 6 DOF

Simulator and controller for a three-tube concentric tube robot (CTR): every tube can
be translated and rotated at its base, which gives 6 degrees of freedom.

* **Kinematics**: torsionally compliant Cosserat-rod model (Rucker 2010 / Dupont 2010),
  optionally with gravity, a tip force / moment and contact with a rigid channel wall.
* **Inverse kinematics** with exact joint limits, optional tip direction and an elastic
  stability (snapping) constraint; trajectories (line, square, circle, helix).
* **Insertion into a confined space** you define (a channel around a centerline):
  clearance, follow-the-leader, an insertion planner, and wall-guided insertion where
  the robot may touch the wall and is bent by it.
* **Workspace** maps, **neural-network** forward model / IK, and a separate **motor
  control** window for the test bench (3 steppers + 3 servos over Modbus RTU).

![Simulator: Insertion tab after planning the Demo 3D channel (80/80 poses OK) and the 3D view with the channel](docs/images/screenshot.png)

![Test bench: three tube carriages on linear stages, tip tracked by an OptiTrack motion-capture system](docs/images/test_bench.png)

---

## Contents

1. [Quick start](#quick-start)
2. [Project layout](#project-layout)
3. [Conventions (frames, units, joints)](#conventions)
4. [How every tab works](#how-every-tab-works)
5. [The tabs](#the-tabs)
6. [Insertion into a confined space](#insertion-into-a-confined-space)
7. [Kinematic models and solvers](#kinematic-models-and-solvers)
8. [Elastic stability (snapping)](#elastic-stability-snapping)
9. [Neural network](#neural-network)
10. [Files and formats](#files-and-formats)
11. [Motor control](#motor-control)
12. [Using the code without the GUI](#using-the-code-without-the-gui)
13. [Tests, packing](#tests-and-packing)
14. [Troubleshooting](#troubleshooting)
15. [Limitations](#limitations)

---

## Quick start

**Requirements**: Windows, Python 3.10 or newer on the PATH (the `py` launcher or
`python`). The Python packages are listed in `requirements.txt` (numpy, scipy,
matplotlib, numba, pillow, torch, pyserial).

| To start | Double-click | Notes |
|---|---|---|
| Simulator | `run.bat` | first run creates `.venv` and installs the requirements (a few minutes) |
| Motor control window | `run_motor.bat` | uses the same `.venv`; tick *Simulation* to try it without hardware |
| Pack the project as a zip | `pack.bat` | writes `..\<folder>_YYYYMMDD_HHMM.zip` without `.venv`, caches and logs |

Both launchers call `tools\setup_venv.bat`, which re-installs the requirements only when
`requirements.txt` has changed. The windows start without a console; errors are written
to `main.log` / `motor_ui.log` in the project folder.

Manual start (any OS with Tk):

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py         # simulator
.venv\Scripts\python.exe motor_ui.py     # motor control
```

**The first start is slow** (up to a minute): numba compiles the model and caches the
machine code in `core/__pycache__`. Later starts take a few seconds. Do not delete those
cache files unless the code changed.

---

## Project layout

```
CTR/
├─ main.py              entry point of the simulator (run.bat starts this)
├─ motor_ui.py          entry point of the motor control window (run_motor.bat)
├─ run.bat              one-click launcher of the simulator
├─ run_motor.bat        one-click launcher of the motor control window
├─ pack.bat             one-click packing -> ..\CTR_YYYYMMDD_HHMM.zip
├─ requirements.txt
├─ core/                kinematics (no GUI)
│   ├─ ctr_model.py     forward kinematics: Cosserat-rod model, shooting method, numba RK4,
│   │                   external loads, rigid-wall contact, stability measure, design check
│   ├─ ctr_ik.py        inverse kinematics: bounded least squares on the full model,
│   │                   joint limits exact, direction / orientation, stability constraint,
│   │                   trajectory step with continuation
│   ├─ ctr_insert.py    confined-space insertion: channel, clearance, follow-the-leader,
│   │                   deployment strategies, insertion planner, contact regions
│   ├─ ctr_datagen.py   training-data and workspace sampling on all CPU cores
│   └─ parallel.py      shared pool of worker processes
├─ neural/
│   └─ ctr_nn.py        neural-network forward model, data generation, training, neural IK
├─ gui/                 Tkinter interface of the simulator
│   ├─ app.py           main window: combines the tabs, main()
│   ├─ tasks.py         the rules every tab follows (background tasks, Stop, button rows,
│   │                   Apply / Defaults, layout helpers)
│   ├─ common.py        file locations, constants, shared helpers
│   └─ tabs/            one module per tab: tubes, model, forward, inverse, trajectory,
│                       insertion, workspace, neural, + view.py (the 3D / 2D views)
├─ motor/               actuator control, independent of the simulator (needs pyserial)
│   ├─ ui.py            6-axis motor control window
│   ├─ robot.py         6-axis synchronized controller (no GUI, no robot model)
│   ├─ modbus_rtu.py    shared Modbus RTU master (CRC, framing, retries)
│   ├─ minas_a6.py      Panasonic MINAS A6SG / A6SF servo (block operation)
│   └─ excd5014m.py     Extion EXCD5014M 5-phase stepper controller
├─ data/                settings written by the programs, loaded again at start-up
│   ├─ tubes.json       tube parameters            (Tube Config -> Apply)
│   ├─ model.json       model and loads            (Model -> Apply)
│   ├─ channel.json     the last applied channel   (Insertion -> Apply)
│   ├─ nn_settings.json neural / parallel settings (Neural -> Settings...)
│   ├─ nn_model.pt      trained network            (Neural -> Train / Save; not in git)
│   ├─ motors.json      motor settings             (motor control window)
│   └─ examples/        ctr_samples.csv (Neural -> Import CSV...),
│                       traj_line_motor.csv (motor window -> Load CSV)
├─ docs/
│   ├─ images/          pictures used in this README
│   └─ datasheets/      the drive protocol documents the motor clients are based on
├─ tests/               regression tests
└─ tools/
    ├─ setup_venv.bat   creates .venv / installs the requirements (used by run*.bat)
    └─ pack.py          the packing script behind pack.bat
```

---

## Conventions

* **Base frame**: origin at the base plate, **z = insertion direction**, x / y across it.
  The 3D view shows this frame (x right, y into the screen, z up by default).
* **Units in the GUI and in files**: mm, deg, N, N mm. Internally the code uses SI
  (m, rad, N, N m).
* **Tubes**: tube 1 = innermost (longest, carries the tip), tube 3 = outermost. Each tube
  is straight with a pre-curved distal part (curvature radius, curved length).
* **Joints** `q = [beta1, beta2, beta3, alpha1, alpha2, alpha3]`:
  * `beta_i` (translation) = position of the base of tube i along z; `beta_i <= 0`
    (the base is behind the base plate). Tube i reaches out to `beta_i + L_i`.
  * `alpha_i` (rotation) of tube i at its carriage. At `alpha_i = 0` the curved part of
    tube i bends toward **+x**; alpha rotates the bending direction counterclockwise
    about +z (90 deg -> +y, 180 deg -> -x). Set by `ZERO_BEND_DEG` in
    `core/ctr_model.py`; networks trained under another convention are rejected.
* **Joint limits** (enforced exactly everywhere): the tube bases cannot pass each other,
  and an inner tube always extends at least as far as the tube around it.
* **Tip direction** angles: theta = angle from +z, phi = azimuth from +x.

---

## How every tab works

All tabs follow the same rules (implemented once, in `gui/tasks.py`):

**Long computations run as background tasks.** Solve IK, Run trajectory, Plan insertion,
Compare strategies, Compute workspace, Generate data, Train and Benchmark:

* the window stays responsive while they run;
* the status bar shows the progress and the elapsed time, and at the end
  *finished / stopped / failed (time)*;
* **one task at a time**: starting another one while a task runs is refused with a
  message (a running *replay* is simply stopped instead);
* every tab's **■ Stop** stops the running task: computations stop after the current
  step (point, pose, epoch), replays at once;
* while a task runs, every action button is disabled except ■ Stop.

**Action rows** always have the same order (each section shows only the buttons it
needs):

```
▶ <main action>   ■ Stop   Replay   Joint plot   Export ...   Clear
```

▶ marks the main action of a section, and a button ending in `...` opens a dialog.

**Settings sections** (Tube Config, Model, Insertion channel) have **Apply** and
**Defaults**. After you edit a field, an orange **● not applied** appears next to the
buttons until you press Apply (if the input is invalid, an error is shown and the marker
stays). Apply saves the settings to `data/`, and they are loaded again at the next start.

**Layout** of every tab: input sections, then options, the action row, the result text
(monospace), and gray help text at the bottom.

**Shared 3D view** (right side): drag to rotate; mouse wheel or *Zoom + / -* to zoom;
*Fit robot*, *Reset view*. Under the plot: tip position and direction, the stability S of
the current pose, the tip shift caused by the loads, and (with a channel) clearance /
contact information.

---

## The tabs

### Tube Config

Total length, curved length, curvature radius (0 = straight), outer / inner diameter
and Young's modulus of each tube. **Apply** checks the values (the inner tube must be the
longest and fit inside the next one), rebuilds the model, saves `data/tubes.json` and
resets the poses / results that belong to the old tubes. **Defaults** restores the
example tube set.

The **snapping check** lists the worst-case stability index of every tube pair (see
[Elastic stability](#elastic-stability-snapping)); "CAN SNAP" means the pair can snap
when its curved parts overlap and are rotated far apart.

### Model

* **Cosserat, load-free** (fast, ~1 ms per pose), or
* **Cosserat with external loads**: gravity (choose the mounting, e.g. *Horizontal,
  gravity +y*, or type any vector in the base frame), tube density, tip force and tip
  moment at the end of tube 1.

**Apply** saves `data/model.json`; every tab uses the selected model. A trained network
belongs to the model it was trained with, so it is dropped (and reloaded if a matching
one is saved). **Defaults** = load-free model, default loads.

### Forward

Sliders for the 3 translations and 3 rotations, with **- / +** buttons that move one
joint by the step (hold to repeat; rotations wrap at +-180 deg). **Home** = every tube
half extended, all rotations zero. The limits are applied automatically.

### Inverse

**Target** x y z (mm), optionally also the tip direction (theta, phi). Options: *Avoid
near-snap configurations, S >= x* (adds the stability constraint) and the *IK solver*
(physics model, neural network, or neural + refine; see [Neural network](#neural-network)).

* **▶ Solve** solves from the current pose; the result shows reached / not reachable,
  position and direction error, solver time, stability S and the joint values (the
  Forward sliders follow).
* **Use current tip** copies the current tip position / direction into the target
  fields; **Clear** removes the target.
* **Jog tip**: the arrow buttons move the target by the step along +-x, +-y, +-z and
  solve at once (hold to repeat), like a jog pendant.

### Trajectory

**Path**: line (start, end, optionally go and come back), square (center, side, tilt),
circle (center, radius, tilt) or helix (bottom center, radius, pitch, turns, axis tilt),
and the number of points. *Preview path* draws it; *Reset to home tip* places the shapes
around the tip of the home pose. **Options**: keep the tip direction constant, avoid
near-snap poses, IK solver.

* **▶ Run** solves the points one after the other, each starting from the previous pose
  (continuation), and draws them as they come.
* **Replay** shows the result again, **Joint plot** plots the joint values and errors.
* The result lists the reached points, position RMSE (total and x / y / z), maximum
  error, direction error, the largest joint step and the smallest S.
* **Export motor CSV...** writes the joint values for the motor window (see
  [Files and formats](#files-and-formats)).

### Insertion

See [Insertion into a confined space](#insertion-into-a-confined-space).

### Workspace

Random joint values within the limits (all 6 joints, or the translations only with the
current rotations); every reachable tip position is a dot. **Color by** height, distance
from the z axis, tip angle, or stability S (red = unstable / near snap), with a color bar.
**▶ Compute** runs on all CPU cores and draws the points while they arrive; **2D views**
shows side and top projections. The result gives the ranges, the largest radius and the
share of near-snap samples.

### Neural

See [Neural network](#neural-network).

---

## Insertion into a confined space

### Channel

The confined space is a tube around a centerline. **Waypoints** `x y z r` (mm, base
frame; the base plate is at the origin, z = insertion direction), one per line; `r` is the
channel radius at that waypoint (linear in between; with only three values the preset
radius is used). The centerline is a spline through the waypoints (untick *Smooth* for
straight segments).

* **Presets** (choose, set the radius, **Load**):
  * *Demo 3D (verified)* (default): a spatial 4-arc channel, the bending plane turns
    60 deg about the channel axis at every arc; arc radii 170 / 130 / 120 / 110 mm,
    total turning 105 deg, 243 mm long, channel radius 12 mm.
  * *Single bend*, *S-curve*, *3D bend*, *Straight* (use the radius entry).
* **Apply** builds the channel and saves `data/channel.json`; **Defaults** = Demo 3D;
  **Import CSV...** reads the same columns (header optional, `,` `;` tab or space
  separated) or a saved `.json`; **Save as...** writes CSV or JSON; **Hide** removes it
  from the views.

Points behind the entrance (first waypoint) or beyond the exit (last waypoint) are
outside the channel and are not checked.

### Editing the waypoints with the mouse

Tick *Edit waypoints with the mouse*: the view switches to the *2D views*, zoomed onto
the channel, with numbered waypoints.

* 2D views: **left click** on empty space adds a waypoint into the nearest segment (the
  coordinate hidden in that view and the radius are interpolated; clicking beyond the
  last / before the first waypoint extends the channel); **drag** a waypoint to move it;
  **right click** deletes it; the **mouse wheel** zooms about the mouse.
* 3D view: **click** a waypoint to select it, **right click** deletes it.
* **Delete selected** (or the Delete key), **Undo** (50 steps). The selected waypoint is
  highlighted in the text box. Every mouse edit is applied and saved at once; the radius
  of a single waypoint is changed in the text box.

### Clearance and follow-the-leader

* **Clearance** = channel radius - distance to the centerline - outer radius of the
  outermost tube at that point, along the whole backbone. Shown under the plot; red
  crosses mark points below 0 (the tube cuts the wall).
* **Follow-the-leader (FTL) deviation** = how far the body is from the curve the tip has
  already swept (start backbone + tip path). 0 mm = the body follows the tip exactly,
  like a train on its track.

### Insertion planner (contact-free)

The tip follows the centerline from the **retracted** pose (every tube at the base plate,
current rotations) or from the **current pose**, down to the insertion depth, in the
given number of steps. Each step is a bounded least-squares problem on the full model
(joint limits exact):

* tip on the centerline (weight 5);
* clearance >= safety margin at every backbone point (weight 20);
* shape goals: keep the body centred, and follow-the-leader (the two weights);
* optionally S >= x (no snapping), and a weak pull toward the previous pose.

A pose is **OK** when the tip is within 0.5 mm of the centerline, no backbone point
touches the wall, **and the joint-space move from the previous pose** (the straight line
the motors follow) does not touch it either. A failed step is split in half; then the
shape weights are relaxed; then other tube rotations are tried. When the tip still cannot
advance, the planner goes back 5 steps and tries other rotation branches (3 times), then
reports **STALLED** with the depth reached. More steps = smaller moves, which helps in
tight channels.

**Replay**, **Joint plot** (joints, clearance, FTL, contact force per pose) and **Export
motor CSV...** (start pose + all poses) work as in the Trajectory tab.

Verified case: with the tubes in `data/tubes.json` and the model in `data/model.json`
(gravity +y), **▶ Plan** with the default settings inserts the *Demo 3D* channel
completely: 80/80 poses OK, no wall contact, clearance >= 4.3 mm, ~25 s. After changing
the tubes it may no longer fit. With these tubes the S-curve and the straight channel
need the rigid-wall mode.

### Wall-guided insertion (rigid wall)

Tick **Rigid wall: contact forces** in the channel section. The robot may then touch the
channel wall and is guided (bent) by it, so it can also pass channels its own curvature
does not fit (e.g. straight or S-shaped).

* **Model**: the full Cosserat model with an extra distributed force: wherever a tube
  surface lies outside the channel, the wall pushes it back toward the centerline,
  `f = k * penetration`, `k = (sum EI of the tubes there) / l0^4` (frictionless; the
  force fades out over 2 mm past the entrance and the exit).
* **l0** (default 10 mm) is the wall model length: the wall is very stiff but not
  perfectly rigid; the model penetration is about (curvature mismatch) x l0^2, typically
  0.5-2 mm. Smaller l0 = less penetration, but harder to solve.
* Contact depends on the path, so the model follows the motion from the last solved pose
  in small joint steps (quasi-static) when needed. All views (Forward sliders, replay)
  use this model while the option is on.
* The info line under the plot shows the total contact force, the number of touching
  points and contact regions, the penetration, the resultant force on the robot
  [Fx, Fy, Fz] and the peak force per length.
* **Force arrows**: every contact region gets an orange arrow in the 3D and 2D views,
  along the wall force, ending at the force-weighted contact centre, labelled with its
  resultant (N); a dot where the force points along the viewing direction.
* **Contact plot**: contact force per unit length (N/mm) and model penetration along the
  backbone of the current pose, with the tube ends marked and every contact region
  listed (s range, |F|, peak).

The planner in wall-guided mode: the tip has to reach each depth along the channel (it
may be pushed off the centerline: weak preference for the centre); contact is allowed;
the safety margin, centring weight and snap check are not used. A pose (and every move
to it) fails if the model does not converge, the penetration exceeds 3 mm, or the total
contact force exceeds *max contact force* (empty = no limit). The summary, joint plot and
motor CSV then show the contact force (`contact_force_N`). Friction is not modelled, so
real insertion forces will be higher.

**Speed** (20 steps to 120 mm depth, 12 mm channel, tubes / model in `data/`):

| Channel | before the solver changes | now |
|---|---|---|
| Straight (heavy contact) | 210 s | 51 s |
| S-curve | 26 s | 13 s |

(see [Solvers](#solvers) for what was changed).

### Compare deployment strategies

Runs three ways of reaching the same final pose (tube i sticks out *Extension i* beyond
the next tube): outer tube first (telescoping), all together, inner tube first, and plots
the FTL deviation (and, with a channel, the clearance) against the insertion depth.
Large values mean the tube design itself cannot follow-the-leader well, whatever the
planner does: change the curvature, curved lengths or stiffness ratio in Tube Config.

---

## Kinematic models and solvers

| Model | Equations | Unknowns | Speed |
|---|---|---|---|
| Cosserat load-free | bending from the precurvatures, torsion ODE per tube | n base torsions | ~1 ms per pose |
| Cosserat with loads | + internal force n and moment m (base frame): n' = -f, m' = -p' x n; bending from (R^T m)_xy + precurvatures | n + 5 (base torsions, base force, base bending moment) | ~2-3 ms per pose |
| + rigid wall | + wall force in f (see above) | n + 5 | depends on the contact |

* Gravity acts on all tubes (density x cross-section); the tip load acts at the distal
  end of tube 1.
* The loaded solution is found by continuation from the load-free one (homotopy on the
  loads), so both models stay on the same equilibrium branch. With zero loads the two
  models agree (< 1e-9 mm, also a regression test). Checked against beam theory
  (straight tube: gravity sag, tip force, tip moment).
* Stability S under loads = determinant of the full shooting Jacobian (equal to the
  load-free S at zero load).
* A trained network stores the model it was trained with. With gravity across the base
  z axis the rotational symmetry no longer holds, so the network then also takes alpha1
  as input.

### Solvers

* **Shooting**: the boundary value problem is solved by shooting on the unknowns at the
  base; the ODEs are integrated with a fixed-step RK4 compiled by numba (~0.05 ms per
  integration).
* **Quasi-Newton with a remembered Jacobian** (full model): the Jacobian of the last
  solved pose is the starting Jacobian of the next one and is updated with Broyden steps;
  a finite-difference Jacobian (n + 5 integrations) is rebuilt only when convergence
  slows down. Nearby poses (trajectories, planner steps) then converge without
  rebuilding it. Same root and tolerance (1e-10) as a full Newton step every iteration.
* **Wall contact warm starts** give up after 12 quasi-Newton steps (97 % of the
  converging solves need fewer) and follow the joint motion in smaller steps instead.
* **Planner derivatives** (wall-guided mode): instead of a full model solve per joint,
  the planner uses first-order states,
  `x(q) = x(q0) - J^-1 [r(x(q0), q) - r(x(q0), q0)]`
  (`ConcentricTubeRobot.linearized_states`): one Jacobian plus two integrations per joint,
  and no solver noise in the derivatives.

---

## Elastic stability (snapping)

* **Stability measure** S = det(d u_z(tube ends) / d u_z(base)), computed from the shooting
  Jacobian at every forward-kinematics call (shown under the plot). S = 1 for
  non-interacting tubes, S > 0 stable, S -> 0 just before a snap, S < 0 unstable.
  `S < 0.5` is flagged as "near snap" (`STABILITY_WARN` in `core/ctr_model.py`). For two
  tubes S reproduces the analytic limits lambda < pi/2 and (Ls/L) lambda tan(lambda) < 1.
* **Design check** (Tube Config): index = (Ls/L) * lambda * tan(lambda) for every tube
  pair, worst case (curved parts overlapping, 180 deg apart); the pair can never snap if
  the index is < 1. Lower it with less curvature, shorter overlap, shorter straight
  sections or torsionally stiffer tubes.
* **Avoidance** (Inverse, Trajectory, Insertion): "Avoid near-snap configurations,
  S >= x" adds the constraint S >= x.
* **Workspace**: "Color by -> Stability S" shows where the near-snap regions are.
* If Newton converges to an unstable equilibrium (S < 0), the forward kinematics searches
  for the stable solution a real robot would settle into.

---

## Neural network

The Neural tab has three sections, used in order:

1. **Training data** (from the Cosserat model): **▶ Generate** samples random joint
   vectors (cold-started, so each joint vector has one label; near-snap samples can be
   excluded) on all CPU cores. The samples depend only on the seed, not on the number of
   processes. **Import CSV... / Export CSV...** load or save samples; when data already
   exists you can add to it or replace it, so simulated and measured samples can be
   mixed (format below). **Clear** removes the data.
2. **Network (MLP)**: **▶ Train** a forward model (default 3 x 256, SiLU, Adam; cosine, plateau
   or one-cycle LR schedule; the loss curve is drawn live):
   * inputs: translations (box parameters, normalised) and sin/cos of the *relative*
     rotations alpha2-alpha1, alpha3-alpha1;
   * outputs: tip position, tip direction, stability S in the frame rotated by -alpha1,
     rotated back analytically (rigid-rotation symmetry is built in).
   The trained network is saved to `data/nn_model.pt` and loaded at start-up if it matches
   the current tubes and model. **Save / Load** do this by hand.
   **Settings...** edits all parameters (saved to `data/nn_settings.json`): data seed,
   **CPU processes for all parallel computations** (0 = all logical cores but one,
   1 = off), hidden units, layers, activation, epochs, batch size, learning rate and
   schedule, early stop, loss (Huber / MSE) and its weights, validation fraction, seeds,
   and the neural IK settings. **Defaults** in the dialog restores them.
3. **Compare with the physical model**: **▶ Benchmark** compares FK speed / accuracy and
   IK time / error of the three solvers.

**Neural IK**: batched Levenberg-Marquardt on the network from 48 starting points (4 in
trajectories); the solution closest to the current pose is chosen. *Neural + refine*
polishes it with the physical model (and falls back to the physics IK with restarts if
needed), so its error is that of the physics model. Choose the solver with *IK solver*
in the Inverse and Trajectory tabs.

---

## Files and formats

| File | Written by | Content |
|---|---|---|
| `data/tubes.json` | Tube Config -> Apply | list of 3 tubes: `length`, `curved_length`, `radius`, `od`, `id` (mm), `E` (GPa) |
| `data/model.json` | Model -> Apply | `loaded`, `preset`, `gravity` (m/s^2), `density` (kg/m^3), `tip_force` (N), `tip_moment` (N mm) |
| `data/channel.json` | Insertion -> Apply | `name`, `smooth`, `waypoints_mm` (rows x y z r) |
| `data/nn_settings.json` | Neural -> Settings... | all neural / parallel settings |
| `data/nn_model.pt` | Neural -> Train / Save | network weights + the tubes / model it belongs to |
| `data/motors.json` | motor window -> Settings | axis settings, sync tolerances |
| `data/measured_samples.csv` | motor window -> Record sample | measured poses (training-data format) |

**Channel CSV** (Insertion -> Import / Save as): columns `x_mm,y_mm,z_mm,r_mm`, header
optional, `,` `;` tab or space separated.

**Training data CSV** (Neural -> Import / Export, header required, any column order,
`,` `;` or tab separated):

```
beta1_mm,beta2_mm,beta3_mm,alpha1_deg,alpha2_deg,alpha3_deg,x_mm,y_mm,z_mm,dx,dy,dz,S
```

Units and signs as in the Forward tab; x y z in the base frame. `dx dy dz S` are
optional: for measured data give only the first 9 columns. Missing values are left out of
the loss, and the neural IK then ignores direction / stability.

**Motor sequence CSV** (Trajectory / Insertion -> Export motor CSV..., motor window ->
Load CSV): `beta1_mm, beta2_mm, beta3_mm, alpha1_deg, alpha2_deg, alpha3_deg,
speed_pct, dwell_s`, then reference columns the motor window ignores (target, tip,
error, S, reached; the insertion export adds `min_clear_mm`, `move_clear_mm`,
`ftl_dev_mm`, `ok`, `contact_force_N`). Rotations are unwrapped, so the rotary axes do
not jump by 360 deg; an empty `speed_pct` = the global speed. Example:
`data/examples/traj_line_motor.csv`.

---

## Motor control

`run_motor.bat` opens the motor window, separate from the simulator: 3 stepper linear
axes (EXCD5014M + slide) and 3 servo rotary axes (MINAS A6 + hollow reducer). Tick
**Simulation** to try it without hardware.

* **Settings**: port / slave / baud / parity per axis, units per rev and lead (mm/rev) or
  reducer ratio, direction sign, offset, max speed, soft limits; the common acceleration
  time and the sync tolerances. Saved to `data/motors.json`.
* **6-axis synchronized moves** (targets, jog, waypoint CSV):
  1. one trapezoidal profile for all axes (same total time and acceleration time, each
     axis scaled to its distance), so all six move along one straight line in joint
     space and arrive together;
  2. each drive is loaded first (target, speed, acceleration from the common profile),
     then all start together: the servos with one broadcast frame, the steppers right
     after it, different ports in parallel;
  3. while moving, the sync error (how far the axes are apart from the common profile,
     in mm / deg) is shown; every axis stops if it exceeds the tolerance, if a soft limit
     is exceeded or on a drive alarm.
  The acceleration time is adjusted so every drive can follow it (stepper slope limits,
  servo accel range); the move report says when this happens.
* **Multi-point sequence** (tab under the motion panel): a table of points, each run as
  one synchronized move, stopping at every point.
  * add points with **Teach** (current position) or **Add targets as point**; edit with
    **Point -> targets** (or double-click) and **Update point from targets**; Up / Down /
    Delete / Clear all;
  * per point: speed % (empty = the global speed) and dwell time; empty axis cells = keep
    that axis;
  * **Run sequence**, **Run from selected**, **Go to selected**; repeat count (0 = until
    STOP ALL); the running point is highlighted;
  * the whole sequence is checked against the limits before the first move;
  * **Save CSV / Load CSV** (motor sequence format above).
* **Command interlock**: a move, jog or home is only sent if the previous command
  finished without error and really ended at its target, and every axis answers, is not
  busy, has no alarm and is energised (servo ON, stepper hold = 0). A failed or stopped
  command puts the controller in FAULT (red banner); new commands are refused until
  **Reset** (clears drive alarms, then re-checks). **Check ready** lists what currently
  blocks a command.
* **Rail gaps** (Settings -> Linear rail): the three linear carriages share one rail,
  `[limit] -g0- [Linear 1] -g1- [Linear 2] -g2- [Linear 3] -g3- [limit]`. Measure the four
  clear distances once, enter them, and press **Use current position** (or type the
  positions at which they were measured); choose which way a positive move goes and the
  minimum gap. The gaps are shown live under the axis table (red = below the minimum).
  Every target and every read-back during a move must keep all gaps >= the minimum; a gap
  that is already too small may only grow.
* **Calibrate** defines the current position as the target values (offsets).
* **Record sample** appends the six positions and a measured tip x y z to
  `data/measured_samples.csv`, which the simulator's Neural tab can import.
* `robot.py` only does the control. An application can add its own limits through
  `SixAxisController.extra_check(positions)`.

### Drives from the command line

Run in the project folder; the drive set-up you need first is described at the top of
each file, the protocol documents are in `docs/datasheets/`.

```
python -m motor.minas_a6  --port COM3 --slave 1 --baud 115200 info
python -m motor.minas_a6  --port COM3 servo on
python -m motor.minas_a6  --port COM3 rel 10000 --rpm 300
python -m motor.excd5014m --port COM4 --slave 1 status
python -m motor.excd5014m --port COM4 rel 1600
```

* **MINAS A6** (A6SG / A6SF only; A6SE has no Modbus): set Pr5.37 = 2 (RS485), Pr5.30
  baud rate, Pr5.31 axis, Pr5.38 parity, and Pr6.28 = 1 (block operation by Modbus),
  then power-cycle the drive. Moves use block 255 and speed profile 15.
* **EXCD5014M**: 115200 8N1, station ID >= 1. Switch it to Modbus once in the ASCII
  terminal with `mbus=1,<id>`, then save. The USB port cannot do Modbus: use RS485 or
  RS232.
* 32-bit word order: both documents leave it unclear, so call `check_word_order()` once
  after connecting (the command-line tools do this).

---

## Using the code without the GUI

Run from the project folder (or put it on `sys.path`). Units are SI.

```python
import numpy as np
from core.ctr_model import ConcentricTubeRobot, Loads, Wall
from core.ctr_ik import inverse_kinematics
from core import ctr_insert

# forward kinematics (load-free)
robot = ConcentricTubeRobot()                 # default tubes; or a list of Tube(...)
q = robot.home()                              # [beta1..3 (m), alpha1..3 (rad)]
st = robot.forward(q, with_stability=True)
print(st.tip_pos, st.tip_R[:, 2], st.stability)   # tip (m), tip direction, S

# inverse kinematics
res = inverse_kinematics(robot, [0.02, -0.04, 0.17], q0=q)
print(res.success, res.error, res.q)

# with gravity (robot horizontal) and a tip force
loaded = ConcentricTubeRobot(loads=Loads(gravity=(0, -9.81, 0), tip_force=(0, 0, -0.1)))

# a channel, its clearance, and wall-guided insertion planning
ch = ctr_insert.preset_channel("S-curve", 12.0)             # radius in mm
c = ctr_insert.clearance(robot, st, ch)
print(c.min, c.n_contact)
opt = ctr_insert.InsertOptions(contact=True, w_center=0.0)  # rigid wall
planner = ctr_insert.InsertionPlanner(loaded, ch, opt)
poses = planner.run(ctr_insert.retracted(loaded), depth_m=0.12, n_steps=20)
print(sum(p.success for p in poses), "/", len(poses), "poses OK")

# the contact model directly
walled = ConcentricTubeRobot(wall=Wall(ch.C, ch.r, contact_len=10e-3))
```

---

## Tests and packing

```
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

* `tests/test_core.py`: load-free vs loaded model at zero load, gravity sag direction, IK
  on a reachable target, channel presets and clearance; wall contact: the quasi-Newton
  warm start gives the same pose as a cold start, and the first-order states match full
  solves.
* `tests/test_gui.py`: builds every tab, then checks the shared task flow (buttons
  disabled while a task runs, one task at a time, Stop). Skipped without a display.

About 20 s. **pack.bat** zips the project for sharing (edit the exclude lists at the top
of `tools/pack.py`); `run.bat` recreates `.venv` on the other computer.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| First start takes long | numba compiles once and caches in `core/__pycache__`; later starts are fast |
| The window does not open | look at `main.log` in the project folder; delete `.venv` and run `run.bat` again to reinstall |
| "'...' is still running" | only one computation at a time: press ■ Stop or wait |
| IK "NOT reachable" | the target is outside the workspace (see the Workspace tab), or the direction constraint is too strict |
| Near snap / UNSTABLE under the plot | tick "Avoid near-snap configurations"; check the design in Tube Config |
| Planner reports STALLED | more steps, a smaller safety margin, other start rotations, or the rigid-wall mode; check the tube design with *Compare deployment strategies* |
| Wall-guided mode is slow / does not converge | larger l0 (softer wall), more steps (smaller moves) |
| Neural network is not loaded at start | it belongs to other tubes / another model: train again |
| Motor window: no answer from a drive | port / slave / baud / parity in Settings, RS485 wiring, the drive's Modbus parameters (see Motor control) |

---

## Limitations

* No friction or clearance between the tubes; no friction at the channel wall (real
  insertion forces will be higher).
* The wall is slightly compliant (see l0); the channel is a tube around a centerline (no
  arbitrary meshes yet).
* External loads (gravity, tip load) only with the "with external loads" model.
* Constraining the tip direction makes the reachable workspace much smaller.
* Plans are open loop (no feedback from the tracking system during the motion).
