"""
6-axis motion controller (no GUI, no robot model): 3 stepper linear axes
(EXCD5014M + slide) and 3 servo rotary axes (MINAS A6 + hollow reducer),
moved as ONE synchronized system.

Axis positions are in user units: mm for the stepper axes, deg for the servo axes.
    motor units = offset + sign * scale * position
    stepper  scale = pulses_per_rev / lead_mm          [pulse / mm]
    servo    scale = units_per_rev * gear_ratio / 360  [command unit / deg]

6-axis synchronization (move)
-----------------------------
1. Plan   : one trapezoidal profile for all axes - the same total time T and the
            same acceleration time ta. Axis i runs at v_i = D_i / (T - ta), so at
            every instant every axis has covered the same fraction s(t) of its
            distance: the 6-D position moves on a straight line start -> target.
            T is set by the axis that needs the longest time at its max speed.
2. Prepare: every drive gets its target, speed and acceleration without moving
            (servo: block table + block number; stepper: svs / svr / str). The
            acceleration parameters are derived from ta per drive (stepper str
            [ms/Kpps], servo [ms per 3000 r/min]).
3. Trigger: all axes start together. Servos sharing a port are started with ONE
            broadcast frame (STB coil to address 0); steppers are started back to
            back; different ports are triggered in parallel threads.
4. Monitor: the axes' progress fractions are compared while moving; their spread
            (in mm / deg) is the sync error. Every axis stops if the sync error or
            a soft limit is exceeded, or on a drive alarm. At the end every axis
            must be at its target.

Command interlock (ensure_ready, before every move / jog / home)
-----------------------------------------------------------------
A new motion command is only sent if
  * the previous command finished without error (otherwise the controller is in
    the FAULT state until reset() is called),
  * the previous move really ended at its target,
  * every axis answers, is not busy, has no alarm and is energised (servo ON).

Rail gaps (linear axes 1-3 share one rail)
------------------------------------------
    [limit] -g0- [carriage 1] -g1- [carriage 2] -g2- [carriage 3] -g3- [limit]
The four clear distances are measured once at known axis positions (rail_ref).
From then on gap_k follows from the positions, and every target and every
read-back during a move must keep all four gaps >= rail_min_gap. The gaps are
linear in the positions, so a straight-line synchronized move between two
allowed positions is allowed along the whole path.

An application can add its own limits through `extra_check(positions) -> [errors]`,
which is applied to the target and to every read-back during a move.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field

N_AX = 6


class Aborted(Exception):
    pass


class SafetyStop(Exception):
    pass


class NotReady(Exception):
    """A new command was refused: the previous one did not finish cleanly, or an
    axis is busy, in alarm, not energised or not responding."""


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass
class AxisConfig:
    name: str
    kind: str                 # "stepper" or "servo"
    port: str = "COM4"
    slave: int = 1
    baud: int = 115200
    parity: str = "N"         # E / O / N
    per_rev: float = 1500     # stepper: pulses per rev (div) ; servo: command units per rev
    ratio: float = 5.0        # stepper: lead mm/rev ; servo: reducer gear ratio
    sign: int = 1             # +1 / -1
    offset: float = 0.0       # motor units at position 0
    max_speed: float = 10.0   # mm/s or deg/s
    min: float = -1e9         # soft limits (mm / deg)
    max: float = 1e9
    enabled: bool = True

    @property
    def unit(self) -> str:
        return "mm" if self.kind == "stepper" else "deg"

    @property
    def scale(self) -> float:
        if self.kind == "stepper":
            return self.per_rev / self.ratio
        return self.per_rev * self.ratio / 360.0

    def to_units(self, pos: float) -> float:
        return self.offset + self.sign * self.scale * pos

    def to_pos(self, units: float) -> float:
        return (units - self.offset) / (self.sign * self.scale)


@dataclass
class RobotConfig:
    axes: list = field(default_factory=list)
    accel_time_s: float = 0.3       # common acceleration / deceleration time
    sync_tol: float = 2.0           # max sync error during a move (mm or deg)
    limit_tol: float = 0.5          # allowed soft-limit overshoot during a move
    target_tol: float = 0.05        # final position check (mm or deg)
    servo_broadcast: bool = True    # start the servos with one broadcast STB frame
    shortest_rotation: bool = True  # servo axes take the shorter way (targets mod 360)
    # rail gaps of the linear axes 1-3 (see the module docstring)
    rail_enabled: bool = False
    rail_gaps: list = field(default_factory=lambda: [50.0, 50.0, 50.0, 50.0])  # mm
    rail_ref: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # axis positions at measurement
    rail_dir: int = 1               # +1: a positive move goes towards the right limit (carriage 3)
    rail_min_gap: float = 2.0       # mm

    @staticmethod
    def default() -> "RobotConfig":
        axes = []
        for i in range(3):
            axes.append(AxisConfig(f"Linear {i + 1}", "stepper", "COM4", i + 1,
                                   115200, "N", 1500, 5.0, 1, 0.0, 10.0, min=-500.0, max=500.0))
        for i in range(3):
            axes.append(AxisConfig(f"Rotary {i + 1}", "servo", "COM5", i + 1,
                                   115200, "E", 8388608, 10.0, 1, 0.0, 90.0))
        return RobotConfig(axes)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path: str) -> "RobotConfig":
        if not os.path.exists(path):
            return RobotConfig.default()
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        known = AxisConfig.__dataclass_fields__
        axes = [AxisConfig(**{k: v for k, v in a.items() if k in known}) for a in d.pop("axes")]
        if len(axes) != N_AX:
            raise ValueError(f"{path}: expected {N_AX} axes")
        d = {k: v for k, v in d.items() if k in RobotConfig.__dataclass_fields__}
        return RobotConfig(axes, **d)


# ----------------------------------------------------------------------------
# Motion profile
# ----------------------------------------------------------------------------
def trapezoid_fraction(t: float, T: float, ta: float) -> float:
    """Normalised position s(t) in [0, 1] of a trapezoid with total time T and
    acceleration / deceleration time ta (ta <= T/2)."""
    if T <= 0 or t >= T:
        return 1.0
    if t <= 0:
        return 0.0
    vn = 1.0 / (T - ta)                      # normalised cruise speed
    if t < ta:
        return 0.5 * vn * t * t / ta
    if t <= T - ta:
        return vn * (t - 0.5 * ta)
    r = T - t
    return 1.0 - 0.5 * vn * r * r / ta


def trapezoid_time(f: float, T: float, ta: float) -> float:
    """Inverse of trapezoid_fraction: the time at which fraction f is reached."""
    f = min(max(f, 0.0), 1.0)
    vn = 1.0 / (T - ta)
    f1 = 0.5 * vn * ta                       # fraction at the end of the acceleration
    if f < f1:
        return math.sqrt(2.0 * f * ta / vn)
    if f <= 1.0 - f1:
        return f / vn + 0.5 * ta
    return T - math.sqrt(2.0 * (1.0 - f) * ta / vn)


@dataclass
class Plan:
    T: float                 # total move time (s)
    ta: float                # common acceleration time (s)
    start: list              # positions at start (mm / deg)
    target: list             # positions at the end
    speed: list              # cruise speed per axis (mm/s, deg/s)
    notes: list              # quantisation / clamping remarks

    def ideal(self, t: float) -> list:
        s = trapezoid_fraction(t, self.T, self.ta)
        return [None if a is None else a + s * (b - a) for a, b in zip(self.start, self.target)]


# EXCD5014M: allowed accel slope TR [ms/Kpps] for a given max speed VR [pps]
# (EXCD5014M manual, "斜率(TR)範圍限制對應表")
_EXCD_TR = [(500000, 0.01, 2.04), (250000, 0.01, 8.19), (125000, 0.01, 65.53),
            (62500, 0.03, 65.53), (31250, 0.12, 131.07), (15625, 0.51, 262.14),
            (7812.5, 2.04, 524.28), (3906, 8.19, 1048.57), (1953, 32.76, 65535),
            (976, 132, 65535), (488, 525, 65535), (244, 2098, 65535), (122, 8389, 65535),
            (61, 33555, 65535)]


def excd_tr_range(vr: float):
    lo, hi = 0.01, 2.04
    for vmax, a, b in _EXCD_TR:              # the smallest range that still contains vr
        if vr <= vmax:
            lo, hi = a, b
    return lo, min(hi, 6000.0)               # str parameter range 0.01 .. 6000


# ----------------------------------------------------------------------------
# Drives (one per axis): prepare() loads a move without starting it, trigger() starts
# ----------------------------------------------------------------------------
class StepperDrive:
    """EXCD5014M, units = pulses."""
    kind = "stepper"

    def __init__(self, cfg: AxisConfig, bus):
        from .excd5014m import ExcdStepper, ALARM_CODES, CODES
        self.cfg, self.bus, self._alarm_codes, self._codes = cfg, bus, ALARM_CODES, CODES
        self.d = ExcdStepper(slave=cfg.slave, bus=bus)
        self.d.check_word_order()
        self._target = None

    def position(self) -> float:
        return self.d.position()

    @staticmethod
    def _speeds(speed):
        vr = int(min(max(round(speed), 1), 500000))
        vs = min(int(max(1, min(200, round(0.05 * vr)))), vr)    # low start speed
        return vr, vs

    def ta_range(self, speed: float):
        """Acceleration times (s) this drive can realise at `speed` pulses/s."""
        vr, vs = self._speeds(speed)
        lo, hi = excd_tr_range(vr)
        return lo * (vr - vs) / 1e6, hi * (vr - vs) / 1e6

    def prepare(self, units: float, speed: float, ta: float) -> list:
        """speed in pulses/s, ta in s. Returns remarks about quantisation."""
        notes = []
        vr, vs = self._speeds(speed)
        tr = ta * 1000.0 / max((vr - vs) / 1000.0, 1e-9)    # ms per Kpps
        lo, hi = excd_tr_range(vr)
        if not lo <= tr <= hi:
            tr_c = min(max(tr, lo), hi)
            notes.append(f"{self.cfg.name}: accel slope {tr:.2f} -> {tr_c:.2f} ms/Kpps "
                         f"(hardware limit at {vr} pps), ta {ta:.3f} -> "
                         f"{tr_c * (vr - vs) / 1e6:.3f} s")
            tr = tr_c
        self.d.set("svs", vs)
        self.d.set("svr", vr)
        self.d.set("str", round(tr, 2))
        self._target = int(round(units))
        return notes

    def trigger(self):
        self.d.move_abs(self._target, wait=False)

    def after_trigger(self):
        pass

    def busy(self) -> bool:
        return self.d.is_busy()

    def stop(self):
        self.d.stop()

    def alarm(self) -> str:
        c = self.d.alarm()
        return f"{c:#04x} {self._codes.get(c, '')}" if c in self._alarm_codes else ""

    def clear_alarm(self):
        pass

    def enable(self, on: bool):
        self.d.set("hold", 0 if on else 1)

    def problems(self) -> list[str]:
        p = []
        if self.d.is_busy():
            p.append("still busy")
        a = self.alarm()
        if a:
            p.append(f"alarm {a}")
        if self.d.get("hold") == 1:
            p.append("motor not energised (hold = 1)")
        return p

    def home(self):
        self.d.home(wait=False)

    def close(self):
        pass


class ServoDrive:
    """MINAS A6 (block operation by Modbus, Pr6.28 = 1), units = command units.
    The move is loaded into block 255 with velocity / accel slot 15."""
    kind = "servo"

    def __init__(self, cfg: AxisConfig, bus):
        from .minas_a6 import MinasA6, Coil, Reg, BlockCmd, encode_block_command, END
        self.cfg, self.bus = cfg, bus
        self._C, self._R = Coil, Reg
        self._cmd = lambda: encode_block_command(BlockCmd.ABSOLUTE, 15, 15, 15, 0, END)
        self.d = MinasA6(slave=cfg.slave, bus=bus)
        self.d.check_word_order()

    def position(self) -> float:
        return self.d.position()

    def ta_range(self, speed: float):
        """Accel parameter 0..10000 ms per 3000 r/min -> acceleration time (s)."""
        rpm = int(min(max(round(speed / self.cfg.per_rev * 60.0), 1), 6000))
        return 0.0, 10000.0 * rpm / 3e6

    def prepare(self, units: float, speed: float, ta: float) -> list:
        notes = []
        rpm_f = speed / self.cfg.per_rev * 60.0
        rpm = int(min(max(round(rpm_f), 1), 6000))
        if abs(rpm - rpm_f) > 0.02 * max(rpm_f, 1e-9):
            notes.append(f"{self.cfg.name}: speed {rpm_f:.2f} -> {rpm} r/min "
                         "(the drive takes whole r/min)")
        acc_f = ta * 1000.0 * 3000.0 / rpm
        acc = int(min(max(round(acc_f), 0), 10000))
        if acc != round(acc_f):
            notes.append(f"{self.cfg.name}: accel {acc_f:.0f} -> {acc} ms/3000 r/min "
                         f"(drive limit), ta {ta:.3f} -> {acc * rpm / 3e6:.3f} s - "
                         "lower the accel time or raise this axis' speed")
        if self.d.is_busy():
            raise RuntimeError(f"{self.cfg.name} is still moving")
        self.d.set_block_profile(15, rpm, acc, acc)
        self.d.write_block(255, self._cmd(), int(round(units)))
        self.d.write_coil(self._C.STB, False)
        self.d.write_u16(self._R.BLOCK_NUMBER, 255)
        return notes

    def trigger(self):
        self.d.write_coil(self._C.STB, True)

    def after_trigger(self):
        self.d.write_coil(self._C.STB, False)

    def busy(self) -> bool:
        return self.d.is_busy()

    def stop(self):
        self.d.stop(immediate=True)

    def alarm(self) -> str:
        return self.d.alarm()

    def clear_alarm(self):
        self.d.clear_alarm()

    def enable(self, on: bool):
        self.d.servo_on() if on else self.d.servo_off()

    def problems(self) -> list[str]:
        p = []
        c = self.d.read_coils(0x00A0, 16)          # S-RDY, ALM, ..., FREE (00AFh)
        if c[1]:
            p.append(f"alarm {self.d.alarm() or '(ALM on)'}")
        elif not c[0]:
            p.append("not ready (S-RDY off - main power?)")
        if c[15]:
            p.append("servo OFF")
        if self.d.is_busy():
            p.append("block operation still running")
        return p

    def home(self):
        raise RuntimeError("Servo axes have no homing here - use Calibrate instead.")

    def close(self):
        pass


class SimDrive:
    """Simulated axis with the same trapezoidal profile as the real drives."""

    def __init__(self, cfg: AxisConfig, start_units: float = 0.0, start_delay: float = 0.0):
        self.cfg = cfg
        self.kind = cfg.kind
        self.p0 = self.p1 = float(start_units)
        self.t0 = time.perf_counter()
        self.T = self.ta = 0.0
        self.delay = start_delay                 # emulated start latency
        self._pending = None
        self.on = True
        self.fault_text = ""                     # set to emulate a drive alarm

    def _pos(self):
        s = trapezoid_fraction(time.perf_counter() - self.t0, self.T, self.ta)
        return self.p0 + s * (self.p1 - self.p0)

    def position(self) -> float:
        time.sleep(0.002)
        return self._pos()

    def ta_range(self, speed):
        return 0.0, math.inf

    def prepare(self, units, speed, ta):
        self._pending = (float(units), speed, ta)
        return []

    def trigger(self):
        units, speed, ta = self._pending
        p = self._pos()
        D = abs(units - p)
        self.p0, self.p1 = p, units
        self.ta = ta
        self.T = (D / max(speed, 1e-12) + ta) if D > 0 else 0.0
        self.t0 = time.perf_counter() + self.delay

    def after_trigger(self):
        pass

    def busy(self) -> bool:
        return time.perf_counter() < self.t0 + self.T

    def stop(self):
        p = self._pos()
        self.p0 = self.p1 = p
        self.T = 0.0

    def alarm(self) -> str:
        return self.fault_text

    def clear_alarm(self):
        self.fault_text = ""

    def enable(self, on: bool):
        self.on = on

    def problems(self) -> list[str]:
        p = []
        if self.busy():
            p.append("still busy")
        if self.fault_text:
            p.append(f"alarm {self.fault_text}")
        if not self.on:
            p.append("servo OFF" if self.kind == "servo" else "motor not energised")
        return p

    def home(self):
        self.prepare(self.cfg.to_units(0.0), self.cfg.scale * self.cfg.max_speed, 0.2)
        self.trigger()

    def close(self):
        pass


# ----------------------------------------------------------------------------
# Robot
# ----------------------------------------------------------------------------
class SixAxisController:
    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.drives: list = [None] * N_AX
        self.buses: dict = {}
        self.simulated = False
        self.last_plan: Plan | None = None
        self.last_report: dict = {}
        self.extra_check = None      # optional callable(positions) -> list of errors
        self.fault: str | None = None   # why the last command failed (None = OK)
        self.last_target: list | None = None
        self._lock = threading.RLock()

    # ---- connection ----
    @property
    def connected(self) -> bool:
        return any(d is not None for d in self.drives)

    def connect(self, simulate: bool = False, start_positions=None):
        from .modbus_rtu import ModbusRTU
        self.disconnect()
        self.simulated = simulate
        axes = self.cfg.axes
        try:
            if simulate:
                start = start_positions or [0.0] * N_AX
                # emulate a few ms of start latency per axis, like sequential frames
                self.drives = [SimDrive(a, a.to_units(start[i]), 0.002 * i) if a.enabled
                               else None for i, a in enumerate(axes)]
                return
            for a in axes:   # one bus per serial port, same settings for all its axes
                if not a.enabled:
                    continue
                b = self.buses.get(a.port)
                if b is None:
                    self.buses[a.port] = (ModbusRTU(a.port, a.baud, a.parity),
                                          (a.baud, a.parity.upper()))
                elif b[1] != (a.baud, a.parity.upper()):
                    raise ValueError(f"{a.name}: {a.port} is already open with "
                                     f"{b[1][0]} bps / parity {b[1][1]}")
            for i, a in enumerate(axes):
                if not a.enabled:
                    continue
                bus = self.buses[a.port][0]
                try:
                    self.drives[i] = (StepperDrive if a.kind == "stepper" else ServoDrive)(a, bus)
                except Exception as e:
                    raise RuntimeError(f"{a.name} ({a.port}, slave {a.slave}): {e}") from e
        except Exception:
            self.disconnect()
            raise

    def disconnect(self):
        self.fault, self.last_target = None, None
        for d in self.drives:
            if d is not None:
                d.close()
        for b, _ in self.buses.values():
            try:
                b.close()
            except Exception:
                pass
        self.drives = [None] * N_AX
        self.buses = {}

    def _active(self):
        return [(i, d) for i, d in enumerate(self.drives) if d is not None]

    def update_config(self, axes: list):
        """New axis settings (scales, speeds, limits) for the connected drives."""
        for i, d in enumerate(self.drives):
            if d is not None:
                d.cfg = axes[i]

    # ---- state ----
    def read_positions_timed(self) -> tuple[list, list]:
        """Positions and the time each one was read (s, perf_counter)."""
        pos, ts = [], []
        for i, d in enumerate(self.drives):
            if d is None:
                pos.append(None)
                ts.append(None)
                continue
            u = d.position()
            ts.append(time.perf_counter())
            pos.append(self.cfg.axes[i].to_pos(u))
        return pos, ts

    def read_units(self) -> list:
        return [None if d is None else d.position() for d in self.drives]

    def read_positions(self) -> list:
        u = self.read_units()
        return [None if v is None else self.cfg.axes[i].to_pos(v) for i, v in enumerate(u)]

    def busy(self) -> list:
        return [None if d is None else d.busy() for d in self.drives]

    def alarms(self) -> list:
        return [None if d is None else d.alarm() for d in self.drives]

    # ---- command interlock ----
    def readiness(self) -> list[str]:
        """Everything that prevents a new motion command (empty = ready)."""
        if not self.connected:
            return ["not connected"]
        out = []
        if self.fault:
            out.append(f"previous command failed: {self.fault}")
        for i, d in self._active():
            name = self.cfg.axes[i].name
            try:
                out += [f"{name}: {p}" for p in d.problems()]
            except Exception as e:
                out.append(f"{name}: no response ({e})")
        if self.last_target is not None and not self.fault:
            try:
                pos = self.read_positions()
                for i, (a, t) in enumerate(zip(pos, self.last_target)):
                    if a is not None and t is not None and abs(a - t) > self.cfg.target_tol:
                        out.append(f"{self.cfg.axes[i].name}: previous move not completed "
                                   f"({a:.3f} instead of {t:.3f} {self.cfg.axes[i].unit})")
            except Exception as e:
                out.append(f"position read failed ({e})")
        return out

    def ensure_ready(self):
        problems = self.readiness()
        if problems:
            raise NotReady("Command refused:\n" + "\n".join(problems) +
                           "\n\nCheck the machine, then press Reset.")

    def reset(self):
        """Acknowledge a failed command: clear drive alarms and the FAULT state.
        Raises NotReady if a problem remains (e.g. alarm that needs a power cycle)."""
        for _, d in self._active():
            try:
                d.clear_alarm()
            except Exception:
                pass
        time.sleep(0.1)
        self.fault, self.last_target = None, None
        problems = self.readiness()
        if problems:
            raise NotReady("Still not ready:\n" + "\n".join(problems))

    def _run_command(self, fn):
        """Run a motion command with the interlock; record failure as FAULT."""
        with self._lock:
            self.ensure_ready()
            try:
                return fn()
            except NotReady:
                raise
            except Exception as e:
                self.fault = str(e).splitlines()[0] if str(e) else type(e).__name__
                self.last_target = None
                raise

    # ---- limits ----
    RAIL_NAMES = ("limit-1", "1-2", "2-3", "3-limit")

    def rail_gaps(self, pos: list) -> list:
        """The four clear distances limit|1, 1|2, 2|3, 3|limit (mm) at the given
        positions of the linear axes 1-3 (None where an axis position is unknown)."""
        c = self.cfg
        d = [None if pos[i] is None else c.rail_dir * (pos[i] - c.rail_ref[i]) for i in range(3)]
        g = c.rail_gaps
        out = [None if d[0] is None else g[0] + d[0],
               None if None in (d[0], d[1]) else g[1] + d[1] - d[0],
               None if None in (d[1], d[2]) else g[2] + d[2] - d[1],
               None if d[2] is None else g[3] - d[2]]
        return out

    def set_rail(self, gaps: list, ref: list | None = None):
        """Enter the four measured gaps (mm). ref = linear axis positions at which
        they were measured (default: the current positions)."""
        if len(gaps) != 4 or any(not finite(float(v)) for v in gaps):
            raise ValueError("rail: four gap values are needed")
        if ref is None:
            p = self.read_positions()
            ref = p[:3]
        if len(ref) < 3 or any(v is None for v in ref[:3]):
            raise ValueError("rail: the linear axis positions are unknown")
        self.cfg.rail_gaps = [float(v) for v in gaps]
        self.cfg.rail_ref = [float(v) for v in ref[:3]]

    def check_limits(self, pos: list, tol: float = 1e-6, start: list | None = None) -> list[str]:
        """Soft-limit and rail-gap problems of a position vector (None entries are
        skipped), plus those reported by extra_check. With `start` (the start of the
        move) a gap that was already below the minimum may not shrink further,
        so the carriages can be moved apart again."""
        errs = []
        for i, a in enumerate(self.cfg.axes):
            if pos[i] is not None and not (a.min - tol <= pos[i] <= a.max + tol):
                errs.append(f"{a.name} = {pos[i]:.3f} {a.unit} outside [{a.min:g}, {a.max:g}]")
        if self.cfg.rail_enabled:
            g0 = self.rail_gaps(start) if start is not None else [None] * 4
            for k, g in enumerate(self.rail_gaps(pos)):
                lim = self.cfg.rail_min_gap
                if g0[k] is not None:
                    lim = min(lim, g0[k])
                if g is not None and g < lim - tol:
                    errs.append(f"rail gap {self.RAIL_NAMES[k]} = {g:.3f} mm < {lim:.3f} mm")
        if self.extra_check is not None and all(v is not None for v in pos):
            errs += list(self.extra_check(pos))
        return errs

    # ---- 6-axis synchronized motion ----
    def plan(self, target: list, speed_factor: float = 1.0, cur: list | None = None) -> Plan:
        cur = self.read_positions() if cur is None else cur
        tgt = [None if self.drives[i] is None else (cur[i] if t is None else float(t))
               for i, t in enumerate(target)]
        if self.cfg.shortest_rotation:
            for i in range(3, 6):
                if tgt[i] is not None:
                    d = (tgt[i] - cur[i] + 180.0) % 360.0 - 180.0
                    if d == -180.0 and tgt[i] > cur[i]:
                        d = 180.0                # a tie keeps the typed direction
                    tgt[i] = cur[i] + d
        full = [tgt[i] if tgt[i] is not None else cur[i] for i in range(N_AX)]
        errs = self.check_limits(full, start=cur)
        if errs:
            raise ValueError("Target not allowed:\n" + "\n".join(errs))
        # cruise-equivalent time of the slowest axis
        tc = 0.0
        for i, _ in self._active():
            v = self.cfg.axes[i].max_speed * speed_factor
            tc = max(tc, abs(tgt[i] - cur[i]) / max(v, 1e-12))
        ta = min(self.cfg.accel_time_s, tc)      # short move: triangular profile
        T = tc + ta
        speed = [None if tgt[i] is None or tc <= 0 else abs(tgt[i] - cur[i]) / tc
                 for i in range(N_AX)]
        return Plan(T, ta, list(cur), tgt, speed, [])

    def stop_all(self):
        for _, d in self._active():
            try:
                d.stop()
            except Exception:
                pass
        # servos also by broadcast H-STOP pulse when they share a bus
        if not self.simulated and self.cfg.servo_broadcast:
            from .minas_a6 import Coil
            for bus in {id(d.bus): d.bus for _, d in self._active() if d.kind == "servo"}.values():
                try:
                    bus.write_coil(0, Coil.H_STOP, True)
                    time.sleep(0.02)
                    bus.write_coil(0, Coil.H_STOP, False)
                except Exception:
                    pass

    def _trigger_all(self, moving: list) -> dict:
        """Start every prepared axis as simultaneously as possible.
        Returns trigger time per axis (s, relative to the first)."""
        groups: dict = {}
        for i in moving:
            d = self.drives[i]
            key = id(getattr(d, "bus", d)) if not self.simulated else 0
            groups.setdefault(key, []).append(i)
        stamps: dict = {}
        barrier = threading.Barrier(len(groups))
        errors = []

        def fire(idx):
            try:
                barrier.wait(timeout=2.0)
                servos = [i for i in idx if self.drives[i].kind == "servo"]
                steppers = [i for i in idx if self.drives[i].kind != "servo"]
                if servos and self.cfg.servo_broadcast and not self.simulated and len(servos) > 1:
                    from .minas_a6 import Coil
                    bus = self.drives[servos[0]].bus
                    bus.write_coil(0, Coil.STB, True)          # one frame starts all servos
                    t = time.perf_counter()
                    for i in servos:
                        stamps[i] = t
                    time.sleep(0.005)                          # broadcast processing time
                else:
                    for i in servos:
                        self.drives[i].trigger()
                        stamps[i] = time.perf_counter()
                for i in steppers:
                    self.drives[i].trigger()
                    stamps[i] = time.perf_counter()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=fire, args=(idx,)) for idx in groups.values()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            self.stop_all()
            raise errors[0]
        # release the STB inputs
        for i in moving:
            d = self.drives[i]
            if d.kind == "servo":
                if self.cfg.servo_broadcast and not self.simulated:
                    from .minas_a6 import Coil
                    d.bus.write_coil(0, Coil.STB, False)
                    time.sleep(0.005)
                    break
                d.after_trigger()
        t0 = min(stamps.values())
        return {i: stamps[i] - t0 for i in stamps}

    def move(self, target: list, speed_factor: float = 1.0, stop_event=None,
             progress=None) -> dict:
        """6-axis synchronized move to target positions (mm / deg; None = keep axis).
        progress(positions, sync_error) is called with each read-back.
        Returns a report dict. Raises Aborted / SafetyStop / ValueError."""
        with self._lock:
            self.ensure_ready()
            plan = self.plan(target, speed_factor)      # ValueError: refused, not a fault
            return self._run_command(lambda: self._execute(plan, stop_event, progress))

    def _execute(self, plan: Plan, stop_event, progress) -> dict:
        self.last_plan = plan
        if plan.T <= 0:
            self.last_target = list(plan.target)
            return {"T": 0.0}
        moving = [i for i, _ in self._active()
                  if abs(plan.target[i] - plan.start[i]) > 1e-9]
        self._common_accel(plan, moving)
        for i in moving:
            a = self.cfg.axes[i]
            plan.notes += self.drives[i].prepare(a.to_units(plan.target[i]),
                                                 a.scale * plan.speed[i], plan.ta)
        skew = self._trigger_all(moving)
        rep = self._monitor(plan, moving, stop_event, progress)
        rep["skew_ms"] = max(skew.values()) * 1e3 if skew else 0.0
        rep["notes"] = plan.notes
        self.last_report = rep
        self.last_target = list(plan.target)
        return rep

    def _common_accel(self, plan: Plan, moving: list):
        """Choose the acceleration time inside every drive's realisable range, so that
        all axes really follow the same profile (speeds do not depend on ta)."""
        tc = plan.T - plan.ta
        lo, hi = 0.0, math.inf
        for i in moving:
            a = self.cfg.axes[i]
            r = self.drives[i].ta_range(a.scale * plan.speed[i])
            lo, hi = max(lo, r[0]), min(hi, r[1])
        hi = min(hi, tc)                          # at most a triangular profile
        if lo > hi:
            # no common value: take the middle, so every drive deviates as little as possible
            ta = min(0.5 * (lo + hi), tc)
            plan.notes.append(f"no common acceleration time for all drives "
                              f"(needs >= {lo:.3f} s and <= {hi:.3f} s): using {ta:.3f} s, "
                              "sync is approximate during acceleration")
            plan.ta, plan.T = ta, tc + ta
            return
        ta = min(max(plan.ta, lo), hi)
        if abs(ta - plan.ta) > 1e-6:
            plan.notes.append(f"accel time {plan.ta:.3f} -> {ta:.3f} s so that every drive "
                              "can follow the common profile")
            plan.ta, plan.T = ta, tc + ta

    def _sync_error(self, plan: Plan, j: list, ts: list, moving: list) -> float:
        """Sync error in mm / deg, independent of when each axis was read.

        Each axis' progress fraction is converted into the time at which the common
        profile reaches it; (read time - that time) is how far the axis lags behind.
        The spread of the lags times the axis speed is the sync error. Axes very
        near their start or end (where the lag is undefined) are skipped."""
        lag = {}
        for i in moving:
            f = (j[i] - plan.start[i]) / (plan.target[i] - plan.start[i])
            if 0.02 < f < 0.98:
                lag[i] = ts[i] - trapezoid_time(f, plan.T, plan.ta)
        if len(lag) < 2:
            return 0.0
        ref = sorted(lag.values())[len(lag) // 2]          # median lag
        return max(abs(lag[i] - ref) * plan.speed[i] for i in lag)

    def _monitor(self, plan: Plan, moving: list, stop_event, progress) -> dict:
        t_start = time.perf_counter()
        t_end = t_start + plan.T * 1.5 + 3.0
        worst = 0.0
        k = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                self.stop_all()
                raise Aborted("stopped by user")
            j, ts = self.read_positions_timed()
            e = self._sync_error(plan, j, ts, moving)
            worst = max(worst, e)
            if progress is not None:
                progress(j, e)
            if e > self.cfg.sync_tol:
                self.stop_all()
                raise SafetyStop(f"Synchronization lost: sync error {e:.3f} > "
                                 f"{self.cfg.sync_tol:g} (mm / deg). All axes stopped.")
            lim = self.check_limits(j, tol=self.cfg.limit_tol, start=plan.start)
            if lim:
                self.stop_all()
                raise SafetyStop("Safety stop - limit violated during the move:\n" + "\n".join(lim))
            if k % 5 == 0:
                al = [(i, a) for i, a in enumerate(self.alarms()) if a]
                if al:
                    self.stop_all()
                    raise SafetyStop("Drive alarm: " + ", ".join(
                        f"{self.cfg.axes[i].name}: {a}" for i, a in al))
            elapsed = time.perf_counter() - t_start
            if elapsed > 0.1 and not any(b for b in self.busy() if b):
                break
            if time.perf_counter() > t_end:
                self.stop_all()
                raise SafetyStop("Move timed out")
            k += 1
            time.sleep(0.02)
        if stop_event is not None and stop_event.is_set():
            # STOP ALL halted the drives before this loop saw the flag
            raise Aborted("stopped by user")
        j = self.read_positions()
        off = [(i, j[i] - plan.target[i]) for i in moving
               if abs(j[i] - plan.target[i]) > self.cfg.target_tol]
        if off:
            raise SafetyStop("Target not reached: " + ", ".join(
                f"{self.cfg.axes[i].name} off by {d:+.3f}" for i, d in off))
        return {"T": plan.T, "ta": plan.ta, "elapsed": time.perf_counter() - t_start,
                "sync_max": worst, "positions": j}

    def jog(self, axis: int, delta: float, stop_event=None, progress=None):
        cur = self.read_positions()
        tgt = [None] * N_AX
        tgt[axis] = cur[axis] + delta
        old = self.cfg.shortest_rotation
        self.cfg.shortest_rotation = False       # a jog of 270 deg means 270 deg
        try:
            return self.move(tgt, stop_event=stop_event, progress=progress)
        finally:
            self.cfg.shortest_rotation = old

    # ---- multi-point sequences ----
    def validate_sequence(self, steps: list, repeat: int = 1, start_index: int = 0) -> list[str]:
        """Check every point of a sequence against the limits, resolving 'keep' axes
        (None) and the rotation direction exactly as the moves will. Returns errors."""
        errs = []
        cur = self.read_positions()
        order = list(range(start_index, len(steps)))
        if repeat > 1:
            order += list(range(len(steps)))          # one more round from point 1
        for k in order:
            st = steps[k]
            try:
                p = self.plan(st["pos"], st.get("speed", 1.0), cur=cur)
            except ValueError as e:
                errs.append(f"Point {k + 1}: " + " / ".join(str(e).splitlines()[1:]))
                continue
            cur = [p.target[i] if p.target[i] is not None else cur[i] for i in range(N_AX)]
        return errs

    def run_sequence(self, steps: list, repeat: int = 1, start_index: int = 0,
                     stop_event=None, progress=None, on_step=None) -> list:
        """Run points one after the other, each as a 6-axis synchronized move.

        steps: [{"pos": [6 values, None = keep], "speed": factor 0..1, "dwell": s}, ...]
        Every point waits for the previous move to finish without error (the command
        interlock), moves, then dwells. on_step(round, index, report) after each point.
        repeat <= 0 runs until stopped."""
        if not steps:
            raise ValueError("The sequence is empty.")
        errs = self.validate_sequence(steps, repeat, start_index)
        if errs:
            raise ValueError("Sequence not allowed:\n" + "\n".join(errs))
        reps = []
        rnd = 0
        first = start_index
        while repeat <= 0 or rnd < repeat:
            for k in range(first, len(steps)):
                st = steps[k]
                rep = self.move(st["pos"], st.get("speed", 1.0), stop_event, progress)
                reps.append(rep)
                if on_step is not None:
                    on_step(rnd, k, rep)
                t_end = time.perf_counter() + max(0.0, float(st.get("dwell", 0.0)))
                while time.perf_counter() < t_end:
                    if stop_event is not None and stop_event.is_set():
                        raise Aborted(f"sequence stopped at point {k + 1} (during dwell)")
                    time.sleep(0.02)
            first = 0
            rnd += 1
        return reps

    def run_waypoints(self, points: list, speed_factor: float = 1.0, stop_event=None,
                      progress=None, on_point=None):
        """Plain list of positions -> run_sequence without dwell."""
        steps = [{"pos": p, "speed": speed_factor, "dwell": 0.0} for p in points]
        cb = None if on_point is None else (lambda r, k, rep: on_point(k, rep))
        return self.run_sequence(steps, 1, 0, stop_event, progress, cb)

    # ---- other actions ----
    def enable(self, on: bool, kinds=("servo", "stepper")):
        for i, d in self._active():
            if self.cfg.axes[i].kind in kinds:
                d.enable(on)

    def clear_alarms(self):
        for _, d in self._active():
            d.clear_alarm()

    def home(self, axis: int, stop_event=None, progress=None, timeout: float = 120.0):
        d = self.drives[axis]
        if d is None:
            raise RuntimeError("axis not connected")
        self._run_command(lambda: self._home(axis, d, stop_event, progress, timeout))
        self.last_target = None                  # position redefined by homing

    def _home(self, axis, d, stop_event, progress, timeout):
        d.home()
        time.sleep(0.05)
        t_end = time.perf_counter() + timeout
        while d.busy():
            if stop_event is not None and stop_event.is_set():
                self.stop_all()
                raise Aborted("stopped by user")
            if progress is not None:
                progress(self.read_positions(), None)
            if time.perf_counter() > t_end:
                self.stop_all()
                raise SafetyStop("Homing timed out")
            time.sleep(0.05)
        a = d.alarm()
        if a:
            raise SafetyStop(f"{self.cfg.axes[axis].name}: homing ended with alarm {a}")

    def calibrate(self, positions: list):
        """Define the current motor positions as the given positions (None = keep).
        Changes the offsets in the configuration (save it afterwards)."""
        u = self.read_units()
        for i, j in enumerate(positions):
            if j is None or u[i] is None:
                continue
            a = self.cfg.axes[i]
            old = a.to_pos(u[i])
            a.offset = u[i] - a.sign * a.scale * float(j)
            if i < 3:                            # same physical rail reference
                self.cfg.rail_ref[i] += float(j) - old
        self.last_target = None                  # positions redefined


def fmt_pos(axis: AxisConfig, v) -> str:
    return "-" if v is None else f"{v:.3f}" if axis.kind == "stepper" else f"{v:.2f}"


def finite(v) -> bool:
    return v is not None and math.isfinite(v)
