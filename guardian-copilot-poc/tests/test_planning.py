import pytest

from guardian.planning.planner import ACTIONS, plan, t_safe
from tests.helpers import make_world


def test_tsafe_adapts_to_context():
    base = t_safe(make_world())
    assert t_safe(make_world(driver="FATIGUE_CRITICAL")) > base
    assert t_safe(make_world(road="wet")) > base
    assert t_safe(make_world(abs_health="degraded")) > base
    assert t_safe(make_world(camera_ok=False)) > base
    assert t_safe(make_world(cls="person")) > base      # class-priority 1.4x


def test_risk_table_scores_every_candidate():
    c = plan(make_world(ttc_target=2.0))
    assert [r["action"] for r in c["risk_table"]] == ACTIONS
    assert c["chosen_risk"] == min(r["risk"] for r in c["risk_table"])


def test_planner_escalates_as_ttc_drops():
    assert plan(make_world(ttc_target=12.0))["action"] == "NONE"
    assert plan(make_world(ttc_target=3.5))["action"] == "GRADUATED_WARNING"
    assert plan(make_world(ttc_target=0.8))["action"] == "FULL_BRAKE"


def test_braking_monotonically_reduces_impact_speed():
    """Bat bien vat ly: phanh manh hon => van toc va cham nho hon."""
    table = {r["action"]: r["impact_speed_mps"] for r in
             plan(make_world(ttc_target=0.8))["risk_table"]}
    assert table["NONE"] >= table["PARTIAL_BRAKE_HORN"] >= table["FULL_BRAKE"]


def test_fatigue_makes_warning_useless_so_system_brakes_earlier():
    """Tai xe met khong phan ung canh bao => Planning phai chuyen sang phanh som hon."""
    alert = plan(make_world(ttc_target=3.5, driver="ALERT"))["action"]
    tired = plan(make_world(ttc_target=3.5, driver="FATIGUE_CRITICAL"))["action"]
    order = {a: i for i, a in enumerate(ACTIONS)}
    assert order[tired] > order[alert]


def test_wet_road_escalates_versus_dry():
    order = {a: i for i, a in enumerate(ACTIONS)}
    dry = plan(make_world(ttc_target=2.2, road="dry"))["action"]
    wet = plan(make_world(ttc_target=2.2, road="wet"))["action"]
    assert order[wet] >= order[dry]


def test_no_object_means_no_action():
    from guardian.world_model.world import WorldModel
    wm = WorldModel()
    wm.update_from_can(13.9)
    c = plan(wm.snapshot())
    assert c["action"] == "NONE"
    assert c["evidence"]["ttc_s"] is None
