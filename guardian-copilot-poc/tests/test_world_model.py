import numpy as np
import pytest

from guardian.world_model.kalman import KalmanTrack
from guardian.world_model.tracks import TrackedObject
from guardian.world_model.world import WorldModel
from tests.helpers import make_world


def test_kalman_1d_converges_to_closing_speed():
    tr = KalmanTrack(d0=50.0)
    for k in range(1, 60):
        tr.predict()
        tr.update(50.0 - 5.0 * tr.dt * k)
    assert tr.v_rel == pytest.approx(-5.0, abs=0.6)


def test_tracked_object_estimates_velocity_and_heading():
    t = TrackedObject(40.0, 3.0, "vehicle", 0.9)
    for k in range(1, 40):
        t.predict()
        t.update(40.0 - 6.0 * t.dt * k, 3.0 - 1.0 * t.dt * k)
    assert t.vx == pytest.approx(-6.0, abs=0.8)
    assert t.vy == pytest.approx(-1.0, abs=0.8)
    assert len(t.history) == 10          # rolling window 10 frame (Muc 4.3)


def test_uncertainty_shrinks_as_evidence_accumulates():
    t = TrackedObject(40.0)
    u0 = t.position_uncertainty
    for _ in range(30):
        t.predict()
        t.update(40.0)
    assert t.position_uncertainty < u0    # covariance co lai khi co bang chung


def test_data_association_keeps_stable_ids():
    wm = WorldModel()
    wm.update_from_can(13.9)
    for k in range(15):
        wm.update_from_detections([
            {"px": 40 - 5 * wm.dt * k, "py": 0.0, "cls": "vehicle", "confidence": 0.9},
            {"px": 25 - 2 * wm.dt * k, "py": 3.0, "cls": "vehicle", "confidence": 0.8},
        ])
    ids = sorted(t["id"] for t in wm.snapshot()["dynamic_objects"])
    assert len(ids) == 2                  # khong sinh track ma sau moi frame
    assert all(t.hits >= 10 for t in wm.tracks)


def test_stale_tracks_are_pruned():
    wm = WorldModel()
    wm.update_from_detections([{"px": 30, "py": 0, "cls": "vehicle", "confidence": 0.9}])
    assert len(wm.tracks) == 1
    for _ in range(12):
        wm.update_from_detections([])     # doi tuong bien mat
    assert wm.tracks == []


def test_lead_is_most_dangerous_object_in_corridor():
    wm = WorldModel()
    wm.update_from_can(13.9)
    for k in range(15):
        wm.update_from_detections([
            {"px": 60 - 3 * wm.dt * k, "py": 0.0, "cls": "vehicle", "confidence": 0.9},
            {"px": 20 - 9 * wm.dt * k, "py": 0.5, "cls": "person", "confidence": 0.9},
            {"px": 10, "py": 6.0, "cls": "vehicle", "confidence": 0.9},   # ngoai hanh lang
        ])
    lead = wm.lead
    assert lead.cls == "person"           # TTC nho nhat trong hanh lang ego
    assert lead.in_ego_corridor()


def test_future_world_state_predicts_collision():
    w = make_world(ttc_target=2.0)
    assert w["lead_future"]["collision_within_horizon"] is True
    assert w["lead_future"]["horizon_s"] == 3.0
