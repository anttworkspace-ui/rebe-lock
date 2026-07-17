"""EAR / PERCLOS rolling-window driver monitoring (Vertical 3).

EAR (Eye Aspect Ratio): ty le mo mat, tinh tu 6 landmark quanh mat
(MediaPipe FaceMesh tren pipeline that; o PoC nay nhan EAR scalar lam input).

PERCLOS: ty le thoi gian mat nham (EAR < nguong) trong cua so truot.
Phan biet chop mat binh thuong (~100-300ms) vs microsleep (>=500ms).

Moi nguong doc tu guardian.yaml — khong hardcode.
"""
from collections import deque

from guardian.config.loader import CFG


class PerclosWindow:
    def __init__(self, window_size: int | None = None, fps: int | None = None):
        c = CFG.perception
        self.window = deque(maxlen=window_size or c.perclos_window)
        self.fps = fps or c.fps
        self.ear_threshold = c.ear_closed_threshold
        self.blink_max = c.blink_max_frames
        self.microsleep_min = c.microsleep_frames
        self.warn = c.perclos_warning
        self.crit = c.perclos_critical
        self._closed_run = 0

    def update(self, ear: float) -> dict:
        closed = ear < self.ear_threshold
        self.window.append(1 if closed else 0)
        self._closed_run = self._closed_run + 1 if closed else 0

        perclos = sum(self.window) / max(1, len(self.window))
        microsleep = self._closed_run >= self.microsleep_min
        blink = 0 < self._closed_run <= self.blink_max

        if microsleep or perclos > self.crit:
            state = "FATIGUE_CRITICAL"
        elif perclos > self.warn:
            state = "FATIGUE_WARNING"
        else:
            state = "ALERT"

        return {"ear": ear, "perclos": round(perclos, 3),
                "closed_run_frames": self._closed_run, "is_blink": blink,
                "is_microsleep": microsleep, "driver_state": state}
