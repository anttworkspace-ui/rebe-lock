"""Vehicle Middleware (Vertical 4): python-can virtual bus.

Tren xe that / TC397 lab: doi interface="socketcan", channel="vcan0" hoac "can0".
PoC nay dung interface="virtual" cua python-can (in-process bus) de round-trip
CAN frame that su: encode -> send -> receive -> decode, do latency duoc.

Frame layout (8 byte, arbitration_id=0x2A0 GUARDIAN_CMD):
  byte0: action code   byte1: brake intensity (0-100)
  byte2-3: ttc * 100 (uint16 BE)   byte4: flags   byte5-7: reserved
Telemetry (0x1A0 EGO_SPEED): byte0-1 speed*100 (uint16 BE)
"""
import struct
import time

import can

CMD_ID = 0x2A0
TELEMETRY_ID = 0x1A0

ACTION_CODE = {"NONE": 0, "GRADUATED_WARNING": 1, "PARTIAL_BRAKE_HORN": 2,
               "FULL_BRAKE": 3, "EMERGENCY_STOP": 4}
CODE_ACTION = {v: k for k, v in ACTION_CODE.items()}


class GuardianCanBus:
    def __init__(self, channel: str = "guardian_vcan", interface: str = "virtual"):
        # 2 dau bus tren cung virtual channel: guardian gui, "ECU" nhan
        self.tx = can.Bus(channel=channel, interface=interface, receive_own_messages=False)
        # ECU chi lang nghe frame GUARDIAN_CMD (hardware filter nhu tren ECU that)
        self.rx = can.Bus(channel=channel, interface=interface,
                          can_filters=[{"can_id": CMD_ID, "can_mask": 0x7FF, "extended": False}])

    # ---------- Guardian -> ECU ----------
    def send_command(self, action: str, intensity: float, ttc: float) -> float:
        ttc_u16 = min(65535, int((0 if ttc == float("inf") else ttc) * 100))
        data = struct.pack(">BBHBxxx", ACTION_CODE[action], int(intensity * 100), ttc_u16, 0)
        msg = can.Message(arbitration_id=CMD_ID, data=data, is_extended_id=False)
        t0 = time.perf_counter()
        self.tx.send(msg)
        return (time.perf_counter() - t0) * 1000  # ms

    def ecu_receive(self, timeout: float = 0.05) -> dict | None:
        """Nhan frame CMD moi nhat (drain queue nhu ECU doc mailbox)."""
        latest = self.rx.recv(timeout=timeout)
        while latest is not None:
            nxt = self.rx.recv(timeout=0.0)
            if nxt is None:
                break
            latest = nxt
        if latest is None or latest.arbitration_id != CMD_ID:
            return None
        code, inten, ttc_u16, _ = struct.unpack(">BBHBxxx", bytes(latest.data))
        return {"action": CODE_ACTION[code], "brake_intensity": inten / 100,
                "ttc_s": ttc_u16 / 100, "raw": latest.data.hex()}

    # ---------- ECU telemetry -> Guardian ----------
    def send_telemetry(self, speed_mps: float):
        data = struct.pack(">Hxxxxxx", int(speed_mps * 100))
        self.tx.send(can.Message(arbitration_id=TELEMETRY_ID, data=data, is_extended_id=False))

    def shutdown(self):
        self.tx.shutdown()
        self.rx.shutdown()
