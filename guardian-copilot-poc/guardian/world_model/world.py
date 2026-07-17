"""World Model (Muc 6.1) — trang thai tich luy, KHONG phai detection tuc thoi.

Chua day du 5 nhom nhu proposal:
  Ego Vehicle · Driver State · Dynamic Objects · Static Objects · Road Context
cong Vehicle Health, roi ngoai suy Future World State (3s).

Luong: detections -> calibrate confidence -> data association (nearest-neighbour
co gate) -> Kalman predict/update tren track -> prune track qua han -> snapshot.
Planning doc snapshot nay, khong bao gio doc thang detection.
"""
import numpy as np

from guardian.config.loader import CFG
from guardian.perception.calibration import calibrate_confidence
from guardian.world_model.tracks import TrackedObject


class WorldModel:
    def __init__(self, dt: float | None = None):
        cfg = CFG.world_model
        self.dt = dt if dt is not None else cfg.dt
        self.gate = cfg.association_gate_m
        self.max_age = cfg.max_track_age_frames

        self.tracks: list[TrackedObject] = []
        self.static_objects: list[dict] = []       # bien bao, vat tinh
        self.ego_speed = 0.0                       # m/s tu CAN
        self.driver = {"driver_state": "ALERT", "perclos": 0.0, "p_drowsy": 0.0,
                       "p_drowsy_calibrated": 0.0}
        self.road = {"surface": "dry", "friction": 0.9}
        self.vehicle_health = {"abs": "healthy", "battery_soh": 0.95}
        self.camera_ok = True
        self.frame_id = 0

    # ---------- inputs ----------
    def update_from_can(self, ego_speed_mps: float):
        self.ego_speed = ego_speed_mps

    def update_driver(self, report: dict):
        self.driver.update(report)
        if "p_drowsy" in report:
            self.driver["p_drowsy_calibrated"] = calibrate_confidence(
                report["p_drowsy"], model="driver_monitor")

    def update_road(self, surface: str, friction: float | None = None):
        self.road["surface"] = surface
        self.road["friction"] = friction if friction is not None else (0.55 if surface == "wet" else 0.9)

    def update_static(self, objects: list[dict]):
        self.static_objects = list(objects)

    def update_from_detections(self, detections: list[dict]):
        """detections: [{px, py, cls, confidence}, ...] tu Perception (frame hien tai)."""
        self.frame_id += 1
        for t in self.tracks:
            t.predict()

        unmatched = []
        available = list(self.tracks)
        for det in detections:
            best, best_d = None, self.gate
            for t in available:
                if t.cls != det.get("cls", "vehicle"):
                    continue
                d = np.hypot(t.px - det["px"], t.py - det.get("py", 0.0))
                if d < best_d:
                    best, best_d = t, d
            if best is not None:
                available.remove(best)
                best.update(det["px"], det.get("py", 0.0), det.get("cls"),
                            calibrate_confidence(det.get("confidence", 1.0),
                                                 model="object_detector"))
            else:
                unmatched.append(det)

        for det in unmatched:
            self.tracks.append(TrackedObject(
                det["px"], det.get("py", 0.0), det.get("cls", "vehicle"),
                calibrate_confidence(det.get("confidence", 1.0), model="object_detector"),
                dt=self.dt))

        self.tracks = [t for t in self.tracks if t.age <= self.max_age]

    # tien ich cho kich ban 1 xe phia truoc
    def update_lead(self, distance_m: float, confidence: float = 0.95):
        self.update_from_detections([{"px": distance_m, "py": 0.0,
                                      "cls": "vehicle", "confidence": confidence}])

    # ---------- outputs ----------
    @property
    def lead(self) -> TrackedObject | None:
        """Doi tuong nguy hiem nhat trong hanh lang ego: TTC nho nhat."""
        cands = [t for t in self.tracks if t.in_ego_corridor() and t.hits >= 1]
        if not cands:
            return None
        return min(cands, key=lambda t: t.ttc())

    def snapshot(self) -> dict:
        lead = self.lead
        return {
            "frame_id": self.frame_id,
            "ego_speed_mps": self.ego_speed,
            "ttc": lead.ttc() if lead else float("inf"),
            "lead": lead.to_dict() if lead else None,
            "lead_future": lead.future_state() if lead else None,
            "lead_uncertainty_m": lead.position_uncertainty if lead else None,
            "dynamic_objects": [t.to_dict() for t in self.tracks],
            "static_objects": list(self.static_objects),
            "driver": dict(self.driver),
            "road": dict(self.road),
            "vehicle_health": dict(self.vehicle_health),
            "camera_ok": self.camera_ok,
        }
