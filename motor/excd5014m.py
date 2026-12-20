"""
大內實業 (Extion) EXCD5014M 5-phase stepper controller - Modbus RTU client
===========================================================================

References (in docs/datasheets/):
  EXCD5014M-ModBus-通訊協定-240111.pdf      register map ("v1.2"), examples p.9
  EXCD5014M-MANUAL-V1.4_C240502.pdf         meaning / units of every command

Serial settings: 8 data bits, NO parity, 1 stop bit, 115200 bps (factory; `baude`).
Function codes: 03h read, 06h write single, 10h write multiple.
Slave address 1..254 (= station ID, DIP switch or `id` when idon = 1; must be >= 1),
broadcast FFh.  The USB port cannot do Modbus - use RS485 (CN4) or RS232 (CN3).

Switching the controller to Modbus RTU (once)
---------------------------------------------
In the ASCII terminal (115200 8N1), for station 1:   mbus=1,1
then save with the Modbus frame  01 10 03 03 00 01 02 00 00 95 63
(or call ExcdStepper.save() once connected).  `mbus=0` returns to ASCII mode.

32-bit values (positions, speeds, ...)
--------------------------------------
The protocol document is inconsistent: p.8 says low word first ("1,600,000 is
written as 6A00 0018"), but the p.9 example writes 800000 as 00 0C 35 00
(high word first). Call check_word_order() once: it reads svr / jvr / hvr
(<= 500000, so their high word is <= 7) and selects the right order.

Quick start
-----------
    from motor.excd5014m import ExcdStepper
    with ExcdStepper("COM4", slave=1) as m:
        m.check_word_order()
        m.set_speed(start_pps=200, max_pps=5000, accel_ms_per_kpps=5)
        m.move_rel(1600)                 # pulses, waits until not busy
        print(m.position(), m.alarm_text())

Command line:  python -m motor.excd5014m --port COM4 --slave 1 status
"""
from __future__ import annotations

import argparse
import time

from .modbus_rtu import ModbusRTU, ModbusError, ModbusException  # noqa: F401

# name: (address, number of registers, scale, signed)
#   device value = user value * scale     (e.g. htr 5 ms/Kpps -> 500)
PARAMS = {
    "hdir": (0x0000, 1, 1, False),     # home direction 0 = CCW, 1 = CW
    "hvs": (0x0001, 1, 1, False),      # home start/end speed (pps)
    "htr": (0x0002, 2, 100, False),    # home accel (ms/Kpps)
    "hvr": (0x0004, 2, 1, False),      # home max speed (pps)
    "hsd": (0x0006, 1, 1, False),      # home deceleration divider
    "jvs": (0x0007, 1, 1, False),      # jog start speed (pps)
    "jtr": (0x0008, 2, 100, False),    # jog accel (ms/Kpps)
    "jvr": (0x000A, 2, 1, False),      # jog max speed (pps)
    "svs": (0x000C, 1, 1, False),      # system start speed (pps)
    "str": (0x000D, 2, 100, False),    # system accel (ms/Kpps)
    "svr": (0x000F, 2, 1, False),      # system max speed (pps)
    "div": (0x0011, 1, 0.01, False),   # resolution (pulse/rev, 500..150000)
    "cur": (0x0012, 1, 10, False),     # motor current (A, 0.1..1.4)
    "solmsw": (0x0013, 1, 1, False),   # software limit 0 off / 1 on / 2
    "solm+": (0x0014, 2, 1, True),     # software + limit
    "solm-": (0x0016, 2, 1, True),     # software - limit
    "hty": (0x0018, 1, 1, False),      # home sensor 0 N.O. / 1 N.C.
    "lty+": (0x0019, 1, 1, False),
    "lty-": (0x001A, 1, 1, False),
    "sty": (0x001B, 1, 1, False),
    "oclr": (0x001C, 1, 1, False),
    "auto": (0x001D, 1, 1, False),
    "hold": (0x001E, 1, 1, False),     # 0 = energised, 1 = free
    "idon": (0x001F, 1, 1, False),
    "id": (0x0020, 1, 1, False),
    "pulse": (0x0021, 1, 1, False),    # 0 = mm mode, 1 = pulse mode
    "pitch": (0x0022, 2, 100, False),  # mm
    "hfset": (0x0024, 2, 1, True),     # offset after homing
    "curdwn": (0x0026, 1, 1, False),   # standstill current %
    "extvr": (0x0027, 1, 1, False),
    "htime": (0x0028, 1, 1, False),
    "intime": (0x0029, 1, 1, False),
    "stime": (0x002A, 1, 1, False),
    "baude": (0x002B, 2, 1, False),
    "hmode": (0x002D, 1, 1, False),
    "hloop": (0x002E, 1, 1, False),
    "ifinbit": (0x002F, 1, 1, False),
    "curdwnt": (0x0030, 2, 1, False),  # ms
    "mdir": (0x0032, 1, 1, False),
    "encdiv": (0x0034, 1, 1, False),
    "enc": (0x0035, 1, 1, False),      # 0 open loop, 1 closed loop, 2, 3
    "homez": (0x0036, 1, 1, False),
    "edir": (0x0037, 1, 1, False),
    "zty": (0x0038, 1, 1, False),
    "curm": (0x0039, 1, 1, False),
    "mbus": (0x003A, 1, 1, False),
    "make": (0x003B, 1, 1, False),
    "perr": (0x003C, 1, 1, False),
}

# motion / action registers (write)
ABS, SABS, REL = 0x0100, 0x0102, 0x0104          # 2 regs, signed pulses
START, HOME, STOP, MSTOP = 0x0106, 0x0107, 0x0108, 0x0109
JOG, JOG_STOP = 0x010A, 0x010C
CLR_ENC = 0x0033
OUTON, OUT_CLEAR, OUTOFF, SAVE = 0x0300, 0x0301, 0x0302, 0x0303
# query registers (read)
RMS, RABS, RIN, ROUT, RBY, SENSOR, VER, RSE, RSA = (
    0x0200, 0x0201, 0x0203, 0x0204, 0x0205, 0x0206, 0x0207, 0x0209, 0x020A)
RENC, RALARM = 0x02D4, 0x02D6

LIMIT = 8_300_000            # +/-8300000 = run endlessly until STOP (manual p.10)

CODES = {                    # manual p.11
    0xC0: "no error", 0xC1: "command set", 0xC2: "command error",
    0xC3: "program finished", 0xC4: "busy", 0xC5: "program-only command",
    0xC6: "confirm factory reset?", 0xC7: "homing", 0xC8: "motor running",
    0xC9: "no program loaded", 0xCA: "program error", 0xCB: "paused",
    0xCC: "cannot print parameters in 16-bit mode", 0xCD: "saved",
    0xA1: "flash init error", 0xA2: "home max speed / accel not set",
    0xA3: "program sent", 0xA4: "program invalid", 0xA5: "command value error",
    0xA6: "limit warning", 0xA7: "overshoot during homing", 0xA8: "encoder phase error",
    0xA9: "position compensation error", 0xAA: "duplicate station ID",
    0xB1: "acceleration too high", 0xB2: "acceleration too low", 0xB3: "homing complete",
    0xB4: "TMC429 init error", 0xB5: "motion finished", 0xB6: "busy", 0xB7: "idle",
}
ALARM_CODES = {0xA1, 0xA2, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB1, 0xB2, 0xB4,
               0xC2, 0xCA}


class ExcdStepper:
    def __init__(self, port: str | None = None, slave: int = 1, baudrate: int = 115200,
                 timeout: float = 0.3, retries: int = 2, low_word_first: bool = True,
                 bus: ModbusRTU | None = None):
        """Several controllers on one RS485 line: create one
        ModbusRTU(port, 115200, "N", broadcast_address=0xFF) and pass it as bus=."""
        if not 1 <= slave <= 254:
            raise ValueError("slave address must be 1..254 (station ID 0 cannot use Modbus)")
        self.bus = bus or ModbusRTU(port, baudrate, "N", 1, timeout, retries,
                                    broadcast_address=0xFF)
        self._own_bus = bus is None
        self.slave = slave
        self.low_word_first = low_word_first

    def close(self):
        if self._own_bus:
            self.bus.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- raw access ----
    def _join(self, w0, w1, signed=True):
        lo, hi = (w0, w1) if self.low_word_first else (w1, w0)
        v = hi << 16 | lo
        return v - (1 << 32) if signed and v & 0x80000000 else v

    def _split(self, value):
        v = int(value) & 0xFFFFFFFF
        lo, hi = v & 0xFFFF, v >> 16
        return [lo, hi] if self.low_word_first else [hi, lo]

    def read16(self, addr: int) -> int:
        return self.bus.read_registers(self.slave, addr, 1)[0]

    def read32(self, addr: int, signed: bool = True) -> int:
        return self._join(*self.bus.read_registers(self.slave, addr, 2), signed=signed)

    def write16(self, addr: int, value: int = 0):
        # function 10h like the examples in the protocol document
        self.bus.write_registers(self.slave, addr, [int(value) & 0xFFFF])

    def write32(self, addr: int, value: int, timeout: float | None = None):
        self.bus.write_registers(self.slave, addr, self._split(value), timeout)

    def check_word_order(self) -> bool:
        """Pick the 32-bit word order from svr / jvr / hvr (all <= 500000).
        Returns low_word_first."""
        votes = 0
        for name in ("svr", "jvr", "hvr"):
            w0, w1 = self.bus.read_registers(self.slave, PARAMS[name][0], 2)
            ok_lo = w1 <= 0x0007 and (w1 or w0)     # [low, high]
            ok_hi = w0 <= 0x0007 and (w0 or w1)     # [high, low]
            votes += bool(ok_lo) - bool(ok_hi)
        if votes == 0:
            raise ModbusError("cannot determine the 32-bit word order")
        self.low_word_first = votes > 0
        return self.low_word_first

    # ---- parameters ----
    def get(self, name: str):
        addr, n, scale, signed = PARAMS[name]
        if n == 1:
            raw = self.read16(addr)
        else:
            raw = self.read32(addr, signed)
        v = raw / scale
        return int(v) if scale <= 1 and float(v).is_integer() else v

    def set(self, name: str, value):
        addr, n, scale, _ = PARAMS[name]
        raw = int(round(value * scale))
        if n == 1:
            self.write16(addr, raw)
        else:
            self.write32(addr, raw)

    def parameters(self) -> dict:
        return {k: self.get(k) for k in PARAMS}

    def save(self):
        """Save all parameters to EEPROM (`save`)."""
        self.write16(SAVE, 0)

    def set_speed(self, start_pps: int | None = None, max_pps: int | None = None,
                  accel_ms_per_kpps: float | None = None):
        """System speed profile for abs / rel: svs, svr, str."""
        if start_pps is not None:
            self.set("svs", start_pps)
        if max_pps is not None:
            self.set("svr", max_pps)
        if accel_ms_per_kpps is not None:
            self.set("str", accel_ms_per_kpps)

    # ---- motion ----
    def move_abs(self, position: int, wait: bool = True, timeout: float = 60.0):
        self._check_range(position)
        self.write32(ABS, position)
        if wait:
            self.wait_done(timeout)

    def move_rel(self, distance: int, wait: bool = True, timeout: float = 60.0):
        self._check_range(distance)
        self.write32(REL, distance)
        if wait:
            self.wait_done(timeout)

    def set_position(self, position: int = 0):
        """Change the current absolute position without moving (`sabs`)."""
        self._check_range(position)
        self.write32(SABS, position)

    def home(self, wait: bool = True, timeout: float = 120.0):
        """Origin return using hdir / hvs / hvr / htr / hsd / hmode."""
        self.write16(HOME, 0)
        if wait:
            self.wait_done(timeout)

    def stop(self):
        """Immediate stop, also exits a running program (`stop`)."""
        self.write16(STOP, 0)

    def decel_stop(self):
        """Decelerated stop (`mstop`)."""
        self.write16(MSTOP, 0)

    def start_program(self):
        self.write16(START, 0)

    def jog(self, direction: int = 1, continuous: bool = False):
        """One pulse (continuous=False) or run until jog_stop() at jvr."""
        if continuous:
            self.write32(JOG, LIMIT if direction > 0 else -LIMIT)
        else:
            self.write32(JOG, 1 if direction > 0 else -1)

    def jog_stop(self):
        self.write16(JOG_STOP, 0)

    def clear_encoder(self):
        self.write16(CLR_ENC, 0)

    @staticmethod
    def _check_range(v):
        if not -LIMIT <= int(v) <= LIMIT:
            raise ValueError(f"value must be within +/-{LIMIT}")

    # ---- status ----
    def is_busy(self) -> bool:
        return self.read16(RBY) == 0             # rby: 0 busy, 1 not busy

    def wait_done(self, timeout: float = 60.0, poll: float = 0.02):
        """Wait until the controller is no longer busy. Raises on an alarm code."""
        time.sleep(0.02)                         # let the command register as busy
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if not self.is_busy():
                code = self.alarm()
                if code in ALARM_CODES:
                    raise RuntimeError(f"EXCD5014M: {code:#04x} {CODES.get(code, '')}")
                return
            time.sleep(poll)
        raise TimeoutError("motion did not finish in time")

    def position(self) -> int:
        return self.read32(RABS)

    def encoder(self) -> int:
        """Encoder value, or motor/encoder error when renc = 1."""
        return self.read32(RENC)

    def speed_rpm(self) -> int:
        return self.read16(RMS)

    def inputs(self) -> int:
        """IN3..IN0 as bits 3..0."""
        return self.read16(RIN)

    def outputs(self) -> int:
        return self.read16(ROUT)

    def outputs_on(self, mask: int):
        """Turn on OUT3..OUT0 given as bits (e.g. 0b0010 = OUT1)."""
        self.write16(OUTON, mask & 0xF)

    def outputs_off(self, mask: int):
        self.write16(OUTOFF, mask & 0xF)

    def outputs_clear(self):
        self.write16(OUT_CLEAR, 0)

    def sensors(self) -> int:
        """+Lim / Home / -Lim state (raw value)."""
        return self.read16(SENSOR)

    def special_inputs(self) -> int:
        """START / STOP / HOME / JOG+ / JOG- state (raw value)."""
        return self.read16(RSE)

    def version(self) -> int:
        return self.read32(VER, signed=False)

    def alarm(self) -> int:
        return self.read16(RALARM)

    def alarm_text(self) -> str:
        c = self.alarm()
        return f"{c:#04x} {CODES.get(c, 'unknown')}"

    # ---- program variables / counters ----
    def set_var(self, n: int, value: int):
        """n01..n99 used in stored programs."""
        if not 1 <= n <= 99:
            raise ValueError("n01..n99")
        self.write32(0x0401 + 2 * (n - 1), value)

    def get_var(self, n: int) -> int:
        return self.read32(0x0401 + 2 * (n - 1))

    def set_cnt(self, i: int, value: int):
        """cnt1..cnt50 (compare value for ifcount)."""
        self.write32(0x0270 + 2 * (i - 1), value)

    def get_count(self, i: int) -> int:
        """rcount1..rcount50."""
        return self.read32(0x020C + 2 * (i - 1))

    def reset_count(self, i: int):
        self.write16(0x04C7 + (i - 1), 0)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def _main(argv=None):
    ap = argparse.ArgumentParser(description="EXCD5014M Modbus RTU tool")
    ap.add_argument("--port", required=True)
    ap.add_argument("--slave", type=int, default=1)
    ap.add_argument("--baud", type=int, default=115200)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("params", help="read all parameters")
    p = sub.add_parser("get")
    p.add_argument("name", choices=sorted(PARAMS))
    p = sub.add_parser("set")
    p.add_argument("name", choices=sorted(PARAMS))
    p.add_argument("value", type=float)
    p.add_argument("--save", action="store_true")
    for name in ("rel", "abs"):
        p = sub.add_parser(name)
        p.add_argument("target", type=int, help="pulses")
    sub.add_parser("home")
    sub.add_parser("stop")
    sub.add_parser("monitor", help="position / speed continuously (Ctrl+C)")
    a = ap.parse_args(argv)

    with ExcdStepper(a.port, a.slave, a.baud) as m:
        m.check_word_order()
        if a.cmd == "status":
            print("version  :", m.version())
            print("position :", m.position(), " encoder:", m.encoder())
            print("speed    :", m.speed_rpm(), "rpm   busy:", m.is_busy())
            print(f"inputs   : {m.inputs():04b}   outputs: {m.outputs():04b}   "
                  f"sensors: {m.sensors():#06x}")
            print("alarm    :", m.alarm_text())
            print("word order:", "low word first" if m.low_word_first else "high word first")
        elif a.cmd == "params":
            for k, v in m.parameters().items():
                print(f"{k:8} = {v}")
        elif a.cmd == "get":
            print(a.name, "=", m.get(a.name))
        elif a.cmd == "set":
            m.set(a.name, a.value)
            if a.save:
                m.save()
            print(a.name, "=", m.get(a.name))
        elif a.cmd in ("rel", "abs"):
            (m.move_rel if a.cmd == "rel" else m.move_abs)(a.target)
            print("done, position", m.position())
        elif a.cmd == "home":
            m.home()
            print("homed, position", m.position())
        elif a.cmd == "stop":
            m.stop()
        elif a.cmd == "monitor":
            try:
                while True:
                    print(f"\rpos {m.position():>9}  {m.speed_rpm():>5} rpm  "
                          f"busy {int(m.is_busy())}  {m.alarm_text():30}", end="", flush=True)
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print()


if __name__ == "__main__":
    _main()
