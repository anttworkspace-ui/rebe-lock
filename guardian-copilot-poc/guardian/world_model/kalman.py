"""Compat shim: World Model da tach thanh tracks.py (TrackedObject) + world.py.

Giu lai KalmanTrack 1D (longitudinal) vi van huu ich cho unit test va cho
truong hop chi co radar do khoang cach.
"""
import numpy as np

from guardian.config.loader import CFG
from guardian.world_model.tracks import TrackedObject  # noqa: F401
from guardian.world_model.world import WorldModel      # noqa: F401


class KalmanTrack:
    """Constant-velocity Kalman filter 1D: state [d, v_rel]."""

    def __init__(self, d0: float, v0: float = 0.0, dt: float | None = None):
        k = CFG.world_model.kalman
        self.dt = dt if dt is not None else CFG.world_model.dt
        self.x = np.array([[d0], [v0]], dtype=float)
        self.P = np.eye(2) * 10.0
        self.A = np.array([[1.0, self.dt], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = np.array([[k["process_noise_pos"], 0.0], [0.0, k["process_noise_vel"]]])
        self.R = np.array([[k["measurement_noise"]]])

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x.flatten()

    def update(self, d_measured: float):
        z = np.array([[d_measured]])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P
        return self.x.flatten()

    @property
    def distance(self) -> float:
        return float(self.x[0, 0])

    @property
    def v_rel(self) -> float:
        return float(self.x[1, 0])

    def ttc(self) -> float:
        closing = -self.v_rel
        if closing <= 1e-3:
            return float("inf")
        return max(0.0, self.distance / closing)
