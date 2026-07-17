"""TrackedObject: doi tuong dong trong World Model, KHONG phai detection box.

State vector 4 chieu: x = [px, py, vx, vy]
  px: khoang cach doc (m, duong = phia truoc)
  py: lech ngang so voi tam lan (m)
  vx, vy: van toc tuong doi (m/s)

Moi track giu:
  - id on dinh qua cac frame (data association)
  - class + confidence DA HIEU CHINH (calibrated)
  - covariance P -> uncertainty vi tri/van toc, day vao World Model
  - history: quy dao gan day, khong chi frame hien tai
"""
import math
from collections import deque

import numpy as np

from guardian.config.loader import CFG


class TrackedObject:
    _next_id = 1

    def __init__(self, px: float, py: float = 0.0, cls: str = "vehicle",
                 confidence: float = 1.0, dt: float | None = None):
        cfg = CFG.world_model
        self.dt = dt if dt is not None else cfg.dt
        self.id = TrackedObject._next_id
        TrackedObject._next_id += 1
        self.cls = cls
        self.confidence = confidence

        self.x = np.array([[px], [py], [0.0], [0.0]], dtype=float)
        self.P = np.diag([4.0, 4.0, 25.0, 25.0])

        d = self.dt
        self.A = np.array([[1, 0, d, 0],
                           [0, 1, 0, d],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=float)
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=float)
        qp = cfg.kalman["process_noise_pos"]
        qv = cfg.kalman["process_noise_vel"]
        self.Q = np.diag([qp, qp, qv, qv])
        r = cfg.kalman["measurement_noise"]
        self.R = np.diag([r, r])

        self.age = 0            # so frame ke tu lan update cuoi
        self.hits = 1           # so lan duoc gan measurement
        self.history = deque(maxlen=10)   # rolling window 10 frame (Muc 4.3)
        self.history.append((self.px, self.py))

    # ---------- Kalman ----------
    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        self.age += 1
        return self

    def update(self, px: float, py: float = 0.0, cls: str | None = None,
               confidence: float | None = None):
        z = np.array([[px], [py]])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.age = 0
        self.hits += 1
        if cls:
            self.cls = cls
        if confidence is not None:
            self.confidence = confidence
        self.history.append((self.px, self.py))
        return self

    # ---------- accessors ----------
    @property
    def px(self) -> float:
        return float(self.x[0, 0])

    @property
    def py(self) -> float:
        return float(self.x[1, 0])

    @property
    def vx(self) -> float:
        return float(self.x[2, 0])

    @property
    def vy(self) -> float:
        return float(self.x[3, 0])

    @property
    def heading(self) -> float:
        """Huong di chuyen tuong doi (rad)."""
        return math.atan2(self.vy, self.vx)

    @property
    def position_uncertainty(self) -> float:
        """1-sigma vi tri (m), lay tu covariance — day vao Planning thay vi chi confidence."""
        return float(np.sqrt(self.P[0, 0] + self.P[1, 1]))

    @property
    def velocity_uncertainty(self) -> float:
        return float(np.sqrt(self.P[2, 2] + self.P[3, 3]))

    def ttc(self) -> float:
        closing = -self.vx
        if closing <= 1e-3:
            return float("inf")
        return max(0.0, self.px / closing)

    def future_state(self, horizon: float | None = None) -> dict:
        h = horizon if horizon is not None else CFG.world_model.future_horizon_s
        return {
            "px_future": self.px + self.vx * h,
            "py_future": self.py + self.vy * h,
            "collision_within_horizon": (self.px + self.vx * h) <= 0,
            "horizon_s": h,
        }

    def in_ego_corridor(self, half_width: float = 1.6) -> bool:
        return abs(self.py) <= half_width

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "cls": self.cls,
            "confidence": round(self.confidence, 3),
            "position": (round(self.px, 2), round(self.py, 2)),
            "velocity": (round(self.vx, 2), round(self.vy, 2)),
            "heading_rad": round(self.heading, 3),
            "ttc_s": None if self.ttc() == float("inf") else round(self.ttc(), 2),
            "pos_uncertainty_m": round(self.position_uncertainty, 2),
            "vel_uncertainty_mps": round(self.velocity_uncertainty, 2),
            "hits": self.hits,
            "age": self.age,
            "history_len": len(self.history),
        }
