"""Structured logging: moi quyet dinh -> 1 dong JSON (JSONL).

Muc dich: debug, trinh bay truoc BGK, va lam nguyen lieu cho Drift Detection
(tang 1 "Statistics" trong Fleet Data Management, Muc 9.3).

Moi ban ghi co: timestamp, frame, TTC, Tsafe, action Planning de xuat, action
Safety Kernel duyet, rule kich hoat, latency tung stage, va model version/hash
(traceability: ban model nao dang chay tren xe khi ra quyet dinh nay).
"""
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from guardian.config.loader import CFG


def model_fingerprint(path: str | Path | None = None) -> dict:
    """Version + sha256 cua file model dang chay -> ghi vao moi log record."""
    reg = CFG.model_registry["perception"]
    p = Path(path or reg["path"])
    info = {"name": reg["name"], "version": reg["version"], "path": str(p)}
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        info["sha256"] = h[:16]
        info["size_bytes"] = p.stat().st_size
        info["mtime"] = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()
    else:
        info["sha256"] = None
    return info


class DecisionLogger:
    def __init__(self, path: str | Path = "logs/decisions.jsonl", model_path=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w", encoding="utf-8")
        self.model = model_fingerprint(model_path)
        self.session = {
            "session_id": hex(int(time.time() * 1000))[2:],
            "started_at": datetime.now(timezone.utc).isoformat(),
            "host": platform.platform(),
            "python": platform.python_version(),
            "model": self.model,
            "config_digest": hashlib.sha256(
                json.dumps(dict(CFG), sort_keys=True, default=str).encode()).hexdigest()[:16],
        }
        self._write({"type": "session_start", **self.session})
        self.n = 0

    def _write(self, obj: dict):
        self.f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")

    def log_decision(self, world: dict, candidate: dict, verdict: dict,
                     latencies: dict, scenario: str | None = None):
        self.n += 1
        ttc = world["ttc"]
        self._write({
            "type": "decision",
            "ts": datetime.now(timezone.utc).isoformat(),
            "scenario": scenario,
            "frame_id": world.get("frame_id"),
            "model_version": self.model["version"],
            "model_sha256": self.model["sha256"],
            "ttc_s": None if ttc == float("inf") else round(ttc, 3),
            "t_safe_s": candidate["evidence"]["t_safe_s"],
            "ego_speed_mps": round(world["ego_speed_mps"], 2),
            "driver_state": world["driver"]["driver_state"],
            "p_drowsy_raw": round(world["driver"].get("p_drowsy", 0.0), 3),
            "p_drowsy_calibrated": round(world["driver"].get("p_drowsy_calibrated", 0.0), 3),
            "road": world["road"]["surface"],
            "abs": world["vehicle_health"]["abs"],
            "n_tracks": len(world.get("dynamic_objects", [])),
            "lead_uncertainty_m": world.get("lead_uncertainty_m"),
            "planning_action": candidate["action"],
            "planning_risk": candidate.get("chosen_risk"),
            "risk_table": candidate.get("risk_table"),
            "final_action": verdict["final_action"],
            "brake_intensity": verdict["brake_intensity"],
            "rules_fired": verdict["rules"],
            "approved": verdict["approved"],
            "latency_ms": {k: round(v, 3) for k, v in latencies.items()},
        })

    def log_event(self, kind: str, **kw):
        self._write({"type": "event", "kind": kind,
                     "ts": datetime.now(timezone.utc).isoformat(), **kw})

    def close(self, summary: dict | None = None):
        self._write({"type": "session_end", "records": self.n,
                     "ended_at": datetime.now(timezone.utc).isoformat(),
                     "summary": summary or {}})
        self.f.close()
