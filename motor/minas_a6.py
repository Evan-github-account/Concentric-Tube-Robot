"""
Panasonic MINAS A6 (A6SG / A6SF) - Modbus RTU client
=====================================================

Reference: Panasonic "Modbus communication and Block operation Specification",
No. SX-DSV03042 R3.1
(docs/datasheets/Panasonic_MINAS-A6_Modbus_Block-operation_SX-DSV03042_R3.1.pdf).
Page numbers below ("p.xx") refer to the document's own page numbers.

Supported drives: A6SG (RS485 type, product number ending in G) and A6SF
(multifunction, ending in F). A6SE (basic type, ending in E) has no Modbus
block operation.

Driver set-up (front panel or PANATERM, save to EEPROM, then power-cycle)
-----------------------------------------------------------------------
  Pr5.37 Modbus connection      1 = RS232 (X2 pins 3/4/1), 2 = RS485 (X2 pins 5-8, GND 1)
  Pr5.29 / Pr5.30 baud rate     RS232 / RS485: 0:2400 1:4800 2:9600 3:19200 4:38400
                                5:57600 6:115200 7:230400
  Pr5.31 axis number            1..127 (= slave address; 0 is not allowed with Modbus)
  Pr5.38 parity / stop bit      0:E/1 1:E/2 2:O/1 3:O/2 4:N/1 5:N/2   (default 0 = Even/1)
  Pr5.39 response wait (ms)     0 is fine
  Pr6.28 special function       1 = block operation by Modbus (needed for move_*,
                                home and the 6000h monitors)
  SRV-ON                        if SRV-ON is assigned to an I/F input it is ANDed with
                                coil 0060h - either keep that input ON or unassign it.

32-bit values
-------------
Every 32-bit value uses two registers. The spec gives "1038h = lower 16 bit,
1039h = upper 16 bit" (p.21), so the default is low word first. Call
check_word_order() once (reads the encoder resolution) to confirm it with your
drive; it switches the order automatically if needed.

Quick start
-----------
    from motor.minas_a6 import MinasA6
    with MinasA6("COM3", slave=1, baudrate=115200, parity="E") as drv:
        print(drv.info())
        drv.check_word_order()
        drv.servo_on()
        drv.move_relative(10000, rpm=300)          # command units, waits until done
        print(drv.position())
        drv.servo_off()

Command line:  python -m motor.minas_a6 --port COM3 --baud 115200 info
"""
from __future__ import annotations

import argparse
import struct
import time
from dataclasses import dataclass

from .modbus_rtu import (ModbusRTU, ModbusError, ModbusException,  # noqa: F401
                         crc16, with_crc)


# ----------------------------------------------------------------------------
# MINAS A6 address map (SX-DSV03042)
# ----------------------------------------------------------------------------
class Coil:
    # logic input signal operation (R/W), p.19
    SRV_ON = 0x0060
    A_CLR = 0x0061
    E_STOP = 0x0067
    GAIN = 0x0069
    TL_SEL = 0x0075
    # block operation control operation (R/W), p.20
    STB = 0x0120
    HOME = 0x0122
    H_STOP = 0x0123
    S_STOP = 0x0124
    # logic output state monitor (read only), p.19
    S_RDY = 0x00A0
    ALM = 0x00A1
    INP = 0x00A2
    BRK_OFF = 0x00A3
    ZSP = 0x00A4
    # block operation state monitor (read only), p.20
    BUSY = 0x0140
    HOME_CMP = 0x0141


OUTPUT_FLAGS = {           # coils 00A0h.. read in one request
    0x00A0: "S-RDY", 0x00A1: "ALM", 0x00A2: "INP", 0x00A3: "BRK-OFF", 0x00A4: "ZSP",
    0x00A5: "TLC", 0x00A6: "V-COIN", 0x00A9: "AT-SPEED", 0x00AD: "DBRK",
    0x00AF: "FREE", 0x00B0: "WARN1", 0x00B1: "WARN2", 0x00B2: "P-CMD", 0x00B3: "INP2",
    0x00B4: "V-LIMIT", 0x00B5: "ALM-ATB", 0x00B6: "V-CMD",
}


class Reg:
    MODEL = 0x1000              # 8 regs ASCII, driver part number
    SOFTWARE = 0x1010           # 8 regs ASCII
    SAVE_ALL = 0x1020           # 2 regs, write 6173h -> EEPROM
    STATUSWORD = 0x4000
    ERROR_CODE = 0x4001         # main<<8 | sub
    MOTOR_NAME = 0x4002         # 8 regs ASCII
    TRIP_RESET = 0x4102         # write 7274h -> clear alarm and warning
    ABS_CLEAR = 0x4100          # write 6165h -> absolute multiturn clear
    COMM_RIGHT = 0x4300         # 55h acquire, AAh release
    BLOCK_NUMBER = 0x4414       # block to start (0..255)
    BLOCK_ACTUAL = 0x4416       # currently valid block number
    BLOCK_VELOCITY = 0x4600     # +0..15  r/min
    BLOCK_ACCEL = 0x4610        # +0..15  ms per 3000 r/min
    BLOCK_DECEL = 0x4620        # +0..15  ms per 3000 r/min
    BLOCK_HOME_OFFSET = 0x4631  # 2 regs, command units (Pr60.49)
    BLOCK_POS_LIMIT = 0x4633    # 2 regs (Pr60.50)
    BLOCK_NEG_LIMIT = 0x4635    # 2 regs (Pr60.51)
    BLOCK_HOME_V_HIGH = 0x4637  # r/min (Pr60.52)
    BLOCK_HOME_V_LOW = 0x4638   # r/min (Pr60.53)
    BLOCK_HOME_ACCEL = 0x4639   # ms per 3000 r/min (Pr60.54)
    BLOCK_HOMING_OFF = 0x463A   # 1 = no origin return needed (Pr60.55)
    BLOCK_TABLE = 0x4800        # block n: command at 4800h+4n, data at +2 (2 regs each)
    POS_DEVIATION = 0x4D00      # 2 regs, pulse
    ENCODER_RES = 0x4D02        # 2 regs, pulse/r
    ACTUAL_VELOCITY = 0x4D06    # 2 regs, r/min
    TORQUE_COMMAND = 0x4D08     # 2 regs, 0.05 %
    # 6000h range: only with Pr6.28 != 0
    POS_DEMAND = 0x600B         # 2 regs, command unit (pre-filter command position)
    POS_ACTUAL = 0x600F         # 2 regs, command unit (motor position)
    VEL_ACTUAL = 0x601C         # 2 regs, command unit/s
    FOLLOWING_ERR = 0x609C      # 2 regs, command unit


class BlockCmd:
    """Block command codes, p.49."""
    RELATIVE = 0x01
    ABSOLUTE = 0x02
    INFINITE = 0x03
    HOME = 0x04
    DECEL_STOP = 0x05
    RENEW_VELOCITY = 0x06
    TIMER = 0x07
    OUTPUT = 0x08
    JUMP = 0x09
    BRANCH_EQ = 0x0A
    BRANCH_GT = 0x0B
    BRANCH_LT = 0x0C


def encode_block_command(code: int, arg1: int = 0, arg2: int = 0, arg3: int = 0,
                         arg4: int = 0, arg5: int = 0, arg6: int = 0) -> int:
    """32-bit block command word (p.44):
    byte3 = code, byte2 = arg1|arg2 (4+4 bit), byte1 = arg3 (4) | arg4 (2) | arg5 (2),
    byte0 = arg6 (reserved). Example from p.65: absolute, v=1, a=2, d=3, arg5=2 -> 02123200h."""
    return ((code & 0xFF) << 24 | (arg1 & 0xF) << 20 | (arg2 & 0xF) << 16 |
            (arg3 & 0xF) << 12 | (arg4 & 0x3) << 10 | (arg5 & 0x3) << 8 | (arg6 & 0xFF))


# Block transition condition (argument 5): MSB = continue with the next block,
# LSB = 0 after start / 1 after completion.  END = finish block operation here.
END = 0
NEXT_AFTER_START = 2
NEXT_AFTER_DONE = 3


@dataclass
class Status:
    servo_ready: bool
    alarm: bool
    in_position: bool
    busy: bool
    home_done: bool
    error: str
    flags: dict


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
class MinasA6:
    def __init__(self, port: str | None = None, slave: int = 1, baudrate: int = 9600,
                 parity: str = "E", stopbits: int = 1, timeout: float = 0.3,
                 retries: int = 2, low_word_first: bool = True, bus: ModbusRTU | None = None):
        """Several drives on one RS485 line: create one ModbusRTU and pass it as
        bus= to one MinasA6 per slave address."""
        if not 1 <= slave <= 127:
            raise ValueError("slave (Pr5.31) must be 1..127")
        self.bus = bus or ModbusRTU(port, baudrate, parity, stopbits, timeout, retries)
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
    def read_coils(self, addr: int, count: int = 1) -> list[bool]:
        return self.bus.read_coils(self.slave, addr, count)

    def read_coil(self, addr: int) -> bool:
        return self.read_coils(addr, 1)[0]

    def write_coil(self, addr: int, on: bool):
        self.bus.write_coil(self.slave, addr, on)

    def read_registers(self, addr: int, count: int = 1) -> list[int]:
        return self.bus.read_registers(self.slave, addr, count)

    def read_u16(self, addr: int) -> int:
        return self.read_registers(addr, 1)[0]

    def read_s16(self, addr: int) -> int:
        v = self.read_u16(addr)
        return v - 0x10000 if v & 0x8000 else v

    def write_u16(self, addr: int, value: int):
        self.bus.write_register(self.slave, addr, value)

    def _join(self, w0: int, w1: int) -> int:
        lo, hi = (w0, w1) if self.low_word_first else (w1, w0)
        v = hi << 16 | lo
        return v - (1 << 32) if v & 0x80000000 else v

    def _split(self, value: int) -> list[int]:
        v = value & 0xFFFFFFFF
        lo, hi = v & 0xFFFF, v >> 16
        return [lo, hi] if self.low_word_first else [hi, lo]

    def read_s32(self, addr: int) -> int:
        return self._join(*self.read_registers(addr, 2))

    def read_s32_many(self, addr: int, n: int) -> list[int]:
        r = self.read_registers(addr, 2 * n)
        return [self._join(r[2 * i], r[2 * i + 1]) for i in range(n)]

    def write_s32(self, addr: int, value: int, timeout: float | None = None):
        self.bus.write_registers(self.slave, addr, self._split(value), timeout)

    def read_ascii(self, addr: int, nregs: int = 8) -> str:
        # two characters per register in reverse order (p.21): 414Dh = "MA"
        raw = b"".join(struct.pack("<H", r) for r in self.read_registers(addr, nregs))
        return raw.split(b"\0")[0].decode("ascii", "replace").strip()

    # ---- identification / word order ----
    def info(self) -> dict:
        return {"driver": self.read_ascii(Reg.MODEL), "software": self.read_ascii(Reg.SOFTWARE),
                "motor": self.read_ascii(Reg.MOTOR_NAME)}

    def check_word_order(self) -> int:
        """Read the encoder resolution (a power of two, e.g. 8388608 for 23 bit) and
        choose the word order that gives a sensible value. Returns the resolution."""
        w = self.read_registers(Reg.ENCODER_RES, 2)
        cand = {True: (w[1] << 16) | w[0], False: (w[0] << 16) | w[1]}

        def plausible(v):
            return 1000 <= v <= (1 << 28)

        if plausible(cand[self.low_word_first]):
            return cand[self.low_word_first]
        if plausible(cand[not self.low_word_first]):
            self.low_word_first = not self.low_word_first
            return cand[self.low_word_first]
        raise ModbusError(f"cannot determine word order (encoder resolution words {w})")

    # ---- communication right ----
    def acquire_comm_right(self):
        """Optional. Locks the front panel and enables Err80.0 timeout (Pr5.40), p.24."""
        self.write_u16(Reg.COMM_RIGHT, 0x55)

    def release_comm_right(self):
        self.write_u16(Reg.COMM_RIGHT, 0xAA)

    # ---- servo / alarms ----
    def servo_on(self, wait: float = 2.0):
        """Servo on via coil 0060h. Raises if the drive is in alarm or the motor is not energised."""
        if self.read_coil(Coil.ALM):
            raise RuntimeError(f"Drive in alarm {self.alarm()} - call clear_alarm() first")
        self.write_coil(Coil.SRV_ON, True)
        time.sleep(0.1)                     # spec: no STB within ~100 ms after SRV-ON
        t_end = time.perf_counter() + wait
        while time.perf_counter() < t_end:
            if not self.read_coil(0x00AF):  # FREE = 0 -> motor electrified
                return
            time.sleep(0.02)
        raise RuntimeError("Servo did not turn on (check SRV-ON I/F input, S-RDY, main power)")

    def servo_off(self):
        self.write_coil(Coil.SRV_ON, False)

    def alarm(self) -> str:
        """Current alarm as 'Err26.0', or '' if none."""
        v = self.read_u16(Reg.ERROR_CODE)
        return f"Err{v >> 8}.{v & 0xFF}" if v else ""

    def clear_alarm(self):
        """Trip reset (register 4102h = 7274h). Some alarms need a power cycle."""
        self.write_u16(Reg.TRIP_RESET, 0x7274)

    def emergency_stop(self, on: bool = True):
        """Forced alarm input E-STOP (coil 0067h). Turning it on trips the drive."""
        self.write_coil(Coil.E_STOP, on)

    # ---- parameters (class 0..15) ----
    @staticmethod
    def param_address(cls: int, no: int) -> int:
        """3000h + class*100h + No.*2 (p.22). Example Pr1.10 -> 3114h."""
        if not (0 <= cls <= 15 and 0 <= no <= 127):
            raise ValueError("class 0..15, No. 0..127 (block parameters: use the block_* methods)")
        return 0x3000 + cls * 0x100 + no * 2

    def read_param(self, cls: int, no: int) -> int:
        return self.read_s32(self.param_address(cls, no))

    def write_param(self, cls: int, no: int, value: int, verify: bool = True):
        """Write a servo parameter (RAM). Call save_params() to keep it after power-off.
        Some parameters only take effect after a power cycle."""
        addr = self.param_address(cls, no)
        self.write_s32(addr, value)
        if verify:
            got = self.read_s32(addr)
            if got != value:
                raise ModbusError(f"Pr{cls}.{no:02d}: wrote {value}, read back {got}")

    def save_params(self):
        """Write all parameters to EEPROM (about 300 ms)."""
        self.write_s32(Reg.SAVE_ALL, 0x6173, timeout=2.0)

    # ---- monitors ----
    def position(self) -> int:
        """Actual motor position [command unit] (600Fh, needs Pr6.28 != 0)."""
        return self.read_s32(Reg.POS_ACTUAL)

    def command_position(self) -> int:
        return self.read_s32(Reg.POS_DEMAND)

    def following_error(self) -> int:
        return self.read_s32(Reg.FOLLOWING_ERR)

    def velocity_rpm(self) -> int:
        return self.read_s32(Reg.ACTUAL_VELOCITY)

    def torque_percent(self) -> float:
        return self.read_s32(Reg.TORQUE_COMMAND) * 0.05

    def status(self) -> Status:
        out = self.read_coils(0x00A0, 0x17)
        flags = {name: out[a - 0x00A0] for a, name in OUTPUT_FLAGS.items()}
        blk = self.read_coils(Coil.BUSY, 2)
        return Status(servo_ready=flags["S-RDY"], alarm=flags["ALM"], in_position=flags["INP"],
                      busy=blk[0], home_done=blk[1], error=self.alarm(), flags=flags)

    # ---- block operation tables ----
    def set_block_profile(self, index: int, rpm: int, accel_ms: int = 100,
                          decel_ms: int | None = None):
        """Velocity [r/min] and accel / decel time [ms per 3000 r/min] in slot 0..15."""
        if not 0 <= index <= 15:
            raise ValueError("profile index 0..15")
        self.write_u16(Reg.BLOCK_VELOCITY + index, int(rpm))
        self.write_u16(Reg.BLOCK_ACCEL + index, int(accel_ms))
        self.write_u16(Reg.BLOCK_DECEL + index, int(accel_ms if decel_ms is None else decel_ms))

    def write_block(self, n: int, command: int, data: int = 0):
        """Block n (0..255): command word and 32-bit data in one request."""
        if not 0 <= n <= 255:
            raise ValueError("block number 0..255")
        self.bus.write_registers(self.slave, Reg.BLOCK_TABLE + 4 * n,
                                 self._split(command) + self._split(data))

    def read_block(self, n: int) -> tuple[int, int]:
        cmd, data = self.read_s32_many(Reg.BLOCK_TABLE + 4 * n, 2)
        return cmd & 0xFFFFFFFF, data

    def is_busy(self) -> bool:
        return self.read_coil(Coil.BUSY)

    def start_block(self, n: int, wait: bool = True, timeout: float = 30.0,
                    wait_inp: bool = True):
        """Start block operation at block n: 4414h = n, then STB (coil 0120h) ON/OFF.
        With wait=True, returns when BUSY = 0 (and INP = 1 if wait_inp)."""
        if self.is_busy():
            raise RuntimeError("Block operation already running")
        self.write_coil(Coil.STB, False)               # STB acts on the rising edge
        self.write_u16(Reg.BLOCK_NUMBER, n)
        time.sleep(0.01)                               # >= 10 ms block select -> STB (p.65)
        self.write_coil(Coil.STB, True)
        t_end = time.perf_counter() + 0.5
        while time.perf_counter() < t_end and not self.is_busy():
            time.sleep(0.005)
        self.write_coil(Coil.STB, False)
        if wait:
            self.wait_done(timeout, wait_inp)

    def wait_done(self, timeout: float = 30.0, wait_inp: bool = True, poll: float = 0.02):
        """Wait for BUSY = 0 (block operation finished) and optionally INP = 1
        (motor actually settled). Raises on alarm or timeout."""
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            busy, home_done = self.read_coils(Coil.BUSY, 2)
            alm, inp = self.read_coils(Coil.ALM, 2)
            if alm:
                raise RuntimeError(f"Drive alarm {self.alarm()}")
            if not busy and (inp or not wait_inp):
                return
            time.sleep(poll)
        raise TimeoutError("Block operation did not finish in time")

    def stop(self, immediate: bool = False):
        """Abort block operation: decelerated stop (S-STOP) or immediate stop (H-STOP)."""
        coil = Coil.H_STOP if immediate else Coil.S_STOP
        self.write_coil(coil, True)
        time.sleep(0.02)
        self.write_coil(coil, False)

    # ---- convenience motions (use one scratch block and profile slot) ----
    SCRATCH_BLOCK = 255
    SCRATCH_PROFILE = 15

    def move_relative(self, distance: int, rpm: int = 100, accel_ms: int = 100,
                      decel_ms: int | None = None, wait: bool = True, timeout: float = 30.0):
        """Relative move by `distance` command units. Uses block 255 / profile 15."""
        p = self.SCRATCH_PROFILE
        self.set_block_profile(p, rpm, accel_ms, decel_ms)
        self.write_block(self.SCRATCH_BLOCK,
                         encode_block_command(BlockCmd.RELATIVE, p, p, p, 0, END), int(distance))
        self.start_block(self.SCRATCH_BLOCK, wait, timeout)

    def move_absolute(self, position: int, rpm: int = 100, accel_ms: int = 100,
                      decel_ms: int | None = None, wait: bool = True, timeout: float = 30.0):
        """Absolute move to `position` command units (needs origin, or Pr60.55 = 1)."""
        p = self.SCRATCH_PROFILE
        self.set_block_profile(p, rpm, accel_ms, decel_ms)
        self.write_block(self.SCRATCH_BLOCK,
                         encode_block_command(BlockCmd.ABSOLUTE, p, p, p, 0, END), int(position))
        self.start_block(self.SCRATCH_BLOCK, wait, timeout)

    def home(self, method: int = 2, negative: bool = False, timeout: float = 60.0):
        """Origin return (incremental mode only; absolute mode gives Err94.2).
        method 1: HOME sensor edge + Z phase, 2: HOME sensor edge.
        Velocities: Reg.BLOCK_HOME_V_HIGH / _LOW, accel: Reg.BLOCK_HOME_ACCEL."""
        self.write_block(self.SCRATCH_BLOCK,
                         encode_block_command(BlockCmd.HOME, method, 0, 0, int(negative), END))
        self.start_block(self.SCRATCH_BLOCK, True, timeout)

    def set_position(self, value: int = 0):
        """Define the current position as `value` (origin return method 15)."""
        self.write_block(self.SCRATCH_BLOCK,
                         encode_block_command(BlockCmd.HOME, 15, 0, 0, 0, END), int(value))
        self.start_block(self.SCRATCH_BLOCK, True, 5.0, wait_inp=False)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def _main(argv=None):
    ap = argparse.ArgumentParser(description="Panasonic MINAS A6 Modbus RTU tool")
    ap.add_argument("--port", required=True, help="e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--slave", type=int, default=1, help="axis number Pr5.31")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--parity", default="E", choices=["E", "O", "N"])
    ap.add_argument("--stopbits", type=int, default=1, choices=[1, 2])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="driver / motor names, word order check")
    sub.add_parser("status", help="flags, alarm, position, velocity")
    sub.add_parser("monitor", help="print position / velocity continuously (Ctrl+C)")
    p = sub.add_parser("servo")
    p.add_argument("state", choices=["on", "off"])
    sub.add_parser("clear", help="clear alarm")
    p = sub.add_parser("param", help="read or write Pr<class>.<no>")
    p.add_argument("cls", type=int)
    p.add_argument("no", type=int)
    p.add_argument("value", type=int, nargs="?")
    p.add_argument("--save", action="store_true", help="also write EEPROM")
    for name in ("rel", "abs"):
        p = sub.add_parser(name, help=f"{'relative' if name == 'rel' else 'absolute'} move")
        p.add_argument("target", type=int, help="command units")
        p.add_argument("--rpm", type=int, default=100)
        p.add_argument("--accel", type=int, default=100, help="ms per 3000 r/min")
    p = sub.add_parser("home")
    p.add_argument("--method", type=int, default=2, choices=[1, 2])
    p.add_argument("--negative", action="store_true")
    p = sub.add_parser("stop")
    p.add_argument("--immediate", action="store_true")
    a = ap.parse_args(argv)

    with MinasA6(a.port, a.slave, a.baud, a.parity, a.stopbits) as d:
        if a.cmd == "info":
            for k, v in d.info().items():
                print(f"{k:9}: {v}")
            res = d.check_word_order()
            print(f"encoder  : {res} pulse/r  (32-bit word order: "
                  f"{'low word first' if d.low_word_first else 'high word first'})")
        elif a.cmd == "status":
            d.check_word_order()
            s = d.status()
            print("alarm    :", s.error or "none")
            print("flags    :", " ".join(k for k, v in s.flags.items() if v) or "-")
            print("busy     :", s.busy, "  home done:", s.home_done)
            print("velocity :", d.velocity_rpm(), "r/min")
            try:
                print("position :", d.position(), "(command units)")
            except ModbusException:
                print("position : n/a (set Pr6.28 = 1 for the 6000h monitors)")
        elif a.cmd == "monitor":
            d.check_word_order()
            try:
                while True:
                    print(f"\rpos {d.position():>12}  vel {d.velocity_rpm():>6} r/min  "
                          f"busy {int(d.is_busy())}  {d.alarm():8}", end="", flush=True)
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print()
        elif a.cmd == "servo":
            d.servo_on() if a.state == "on" else d.servo_off()
            print("servo", a.state)
        elif a.cmd == "clear":
            d.clear_alarm()
            print("alarm now:", d.alarm() or "none")
        elif a.cmd == "param":
            d.check_word_order()
            if a.value is not None:
                d.write_param(a.cls, a.no, a.value)
                if a.save:
                    d.save_params()
            print(f"Pr{a.cls}.{a.no:02d} = {d.read_param(a.cls, a.no)}")
        elif a.cmd in ("rel", "abs"):
            d.check_word_order()
            (d.move_relative if a.cmd == "rel" else d.move_absolute)(
                a.target, rpm=a.rpm, accel_ms=a.accel)
            print("done, position", d.position())
        elif a.cmd == "home":
            d.check_word_order()
            d.home(a.method, a.negative)
            print("homed, position", d.position())
        elif a.cmd == "stop":
            d.stop(a.immediate)


if __name__ == "__main__":
    _main()
