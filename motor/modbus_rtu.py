"""
Modbus RTU master over a serial port (RS232 / RS485), shared by the motor clients
(minas_a6.py, excd5014m.py).  Needs pyserial.
"""
from __future__ import annotations

import struct
import threading
import time

try:
    import serial  # pyserial
except ImportError:  # imported lazily so the module can be read without pyserial
    serial = None


# ----------------------------------------------------------------------------
# Modbus RTU transport
# ----------------------------------------------------------------------------
EXCEPTION_NAMES = {          # standard Modbus exception codes
    0x01: "illegal function code",
    0x02: "illegal data address",
    0x03: "illegal data value",
    0x04: "error while processing the request",
}


class ModbusError(Exception):
    """Communication error (timeout, CRC, malformed response)."""


class ModbusException(ModbusError):
    """The drive answered with an exception response."""

    def __init__(self, function: int, code: int):
        self.function, self.code = function, code
        super().__init__(f"function {function:02X}h: exception {code:02X}h "
                         f"({EXCEPTION_NAMES.get(code, 'unknown')})")


def crc16(data: bytes) -> int:
    """Modbus CRC-16 (poly A001h, init FFFFh)."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def with_crc(frame: bytes) -> bytes:
    return frame + struct.pack("<H", crc16(frame))       # CRC low byte first


class ModbusRTU:
    """Minimal Modbus RTU master (function codes 01h 03h 05h 06h 08h 0Fh 10h).
    One instance per serial port; it can be shared by several slaves (thread safe).
    broadcast_address: requests to this address get no response (0 in standard
    Modbus; the EXCD5014M uses FFh)."""

    def __init__(self, port: str, baudrate: int = 9600, parity: str = "E",
                 stopbits: int = 1, timeout: float = 0.3, retries: int = 2,
                 ser=None, broadcast_address: int = 0):
        if ser is None:
            if serial is None:
                raise ImportError("pyserial is required:  pip install pyserial")
            ser = serial.Serial(port=port, baudrate=baudrate, bytesize=8,
                                parity={"E": serial.PARITY_EVEN, "O": serial.PARITY_ODD,
                                        "N": serial.PARITY_NONE}[parity.upper()],
                                stopbits=stopbits, timeout=timeout)
        self.ser = ser
        self.broadcast_address = broadcast_address
        self.timeout = timeout
        self.retries = retries
        bits = 1 + 8 + (parity.upper() != "N") + stopbits
        # silent interval between frames: max(3.5 characters, 0.75 ms)
        self.t0 = max(3.5 * bits / baudrate, 0.00075)
        self._last = 0.0
        self._lock = threading.Lock()

    def close(self):
        self.ser.close()

    # ---- low level ----
    def _read_exact(self, n: int, deadline: float) -> bytes:
        buf = b""
        while len(buf) < n:
            if time.perf_counter() > deadline:
                break
            chunk = self.ser.read(n - len(buf))
            if chunk:
                buf += chunk
        return buf

    def _transact_once(self, slave: int, pdu: bytes, resp_len, timeout: float) -> bytes:
        frame = with_crc(bytes([slave]) + pdu)
        wait = self._last + self.t0 - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self.ser.reset_input_buffer()
        self.ser.write(frame)
        self.ser.flush()
        if slave == self.broadcast_address:  # broadcast: no response
            self._last = time.perf_counter()
            return b""
        deadline = time.perf_counter() + timeout
        head = self._read_exact(3, deadline)
        if len(head) < 3:
            raise ModbusError(f"no response from slave {slave} (timeout)")
        if head[1] & 0x80:                   # exception response: 5 bytes
            rest = self._read_exact(2, deadline)
            resp = head + rest
            if len(resp) < 5 or crc16(resp[:3]) != struct.unpack("<H", resp[3:5])[0]:
                raise ModbusError("bad CRC in exception response")
            self._last = time.perf_counter()
            raise ModbusException(pdu[0], resp[2])
        n = resp_len(head) if callable(resp_len) else resp_len
        resp = head + self._read_exact(n - 3, deadline)
        self._last = time.perf_counter()
        if len(resp) < n:
            raise ModbusError(f"short response ({len(resp)}/{n} bytes)")
        if crc16(resp[:-2]) != struct.unpack("<H", resp[-2:])[0]:
            raise ModbusError("CRC error in response")
        if resp[0] != slave or resp[1] != pdu[0]:
            raise ModbusError(f"unexpected response {resp.hex(' ')}")
        return resp[2:-2]

    def transact(self, slave: int, pdu: bytes, resp_len, timeout: float | None = None) -> bytes:
        """Send a request PDU, return the response data (without address/function/CRC).
        Communication errors are retried; exception responses are not."""
        timeout = self.timeout if timeout is None else timeout
        with self._lock:
            for k in range(self.retries + 1):
                try:
                    return self._transact_once(slave, pdu, resp_len, timeout)
                except ModbusException:
                    raise
                except ModbusError:
                    if k == self.retries:
                        raise
                    time.sleep(0.02)

    # ---- function codes ----
    def read_coils(self, slave: int, addr: int, count: int) -> list[bool]:
        data = self.transact(slave, struct.pack(">BHH", 0x01, addr, count),
                             lambda h: 3 + h[2] + 2)
        bits = []
        for byte in data[1:]:
            bits += [bool(byte >> i & 1) for i in range(8)]
        return bits[:count]

    def read_registers(self, slave: int, addr: int, count: int) -> list[int]:
        data = self.transact(slave, struct.pack(">BHH", 0x03, addr, count),
                             lambda h: 3 + h[2] + 2)
        return list(struct.unpack(f">{count}H", data[1:1 + 2 * count]))

    def write_coil(self, slave: int, addr: int, on: bool):
        self.transact(slave, struct.pack(">BHH", 0x05, addr, 0xFF00 if on else 0x0000), 8)

    def write_coils(self, slave: int, addr: int, values: list[bool]):
        n = len(values)
        packed = bytearray((n + 7) // 8)
        for i, v in enumerate(values):
            if v:
                packed[i // 8] |= 1 << (i % 8)
        self.transact(slave, struct.pack(">BHHB", 0x0F, addr, n, len(packed)) + packed, 8)

    def write_register(self, slave: int, addr: int, value: int):
        self.transact(slave, struct.pack(">BHH", 0x06, addr, value & 0xFFFF), 8)

    def write_registers(self, slave: int, addr: int, values: list[int],
                        timeout: float | None = None):
        n = len(values)
        pdu = struct.pack(f">BHHB{n}H", 0x10, addr, n, 2 * n, *[v & 0xFFFF for v in values])
        self.transact(slave, pdu, 8, timeout)

    def loopback(self, slave: int, value: int = 0x1234) -> bool:
        """Function 08h, sub-function 0000h (echo)."""
        data = self.transact(slave, struct.pack(">BHH", 0x08, 0x0000, value), 8)
        return struct.unpack(">HH", data) == (0, value)
