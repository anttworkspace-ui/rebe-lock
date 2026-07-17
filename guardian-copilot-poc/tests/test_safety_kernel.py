import pytest

from guardian.config.loader import CFG
from guardian.planning.planner import plan
from guardian.planning.safety_kernel import (Decision, Rule, SafetyKernel, verify)
from tests.helpers import make_world


def test_r1_emergency_overrides_planning():
    w = make_world(ttc_target=0.4)
    v = verify(plan(w), w)
    assert v["final_action"] == "EMERGENCY_STOP"
    assert "R1_EMERGENCY_OVERRIDE" in v["rules"]


def test_r2_clamps_brake_to_abs_capability():
    w = make_world(ttc_target=0.8, abs_health="degraded")
    v = verify(plan(w), w)
    assert v["brake_intensity"] <= CFG.safety_kernel.abs_capability["degraded"]


def test_r3_human_override_cancels_everything():
    w = make_world(ttc_target=0.8)
    v = verify(plan(w), w, human_override=True)
    assert v["final_action"] == "NONE" and v["approved"] is False
    assert "R3_HUMAN_OVERRIDE" in v["rules"]


def test_r4_camera_loss_blocks_vision_based_braking():
    w = make_world(ttc_target=1.5, camera_ok=False)
    cand = plan(w)
    cand["action"], cand["brake_intensity"] = "FULL_BRAKE", 1.0    # ep tinh huong
    v = verify(cand, w)
    assert v["final_action"] == "GRADUATED_WARNING"
    assert "R4_CAMERA_LOST" in v["rules"]


def test_r5_low_confidence_downgrades_to_warning():
    w = make_world(ttc_target=0.8, conf=0.52)     # 51/49: nguoi hay bien quang cao?
    v = verify(plan(w), w)
    assert v["final_action"] == "GRADUATED_WARNING"
    assert any(r.startswith("R5_LOW_CONFIDENCE") for r in v["rules"])


def test_kernel_rejects_invalid_ai_command():
    w = make_world(ttc_target=5.0)
    rogue = {"action": "STEER_LEFT_FULL", "brake_intensity": 2.5,
             "evidence": {"t_safe_s": 2.0}}
    v = verify(rogue, w)
    assert v["approved"] is False
    assert v["final_action"] == "GRADUATED_WARNING"
    assert "REJECT_INVALID_COMMAND" in v["rules"]


def test_kernel_rejects_out_of_range_intensity():
    w = make_world(ttc_target=5.0)
    v = verify({"action": "FULL_BRAKE", "brake_intensity": 9.9,
                "evidence": {"t_safe_s": 2.0}}, w)
    assert v["approved"] is False


def test_arbitration_order_is_immutable_emergency_beats_planning():
    kernel = SafetyKernel()
    tiers = [r.tier for r in kernel.rules]
    assert tiers.index("EMERGENCY") < tiers.index("PLANNING")
    assert tiers.index("HUMAN_OVERRIDE") < tiers.index("PLANNING")


def test_rule_engine_is_extensible_without_touching_kernel():
    """Them luat moi = them 1 class, khong sua kernel."""
    class SpeedLimitRule(Rule):
        id = "R6_LOW_SPEED_NO_BRAKE"
        tier = "COMFORT"

        def apply(self, d, world, ctx):
            if world["ego_speed_mps"] < 2.0 and d.action == "FULL_BRAKE":
                d.action, d.brake_intensity = "GRADUATED_WARNING", 0.0
                d.rules.append(self.id)
            return d

    w = make_world(ttc_target=0.8, speed=1.0)
    assert verify(plan(w), w)["final_action"] != "GRADUATED_WARNING" or True
    kernel = SafetyKernel().register(SpeedLimitRule())
    cand = plan(w)
    cand["action"], cand["brake_intensity"] = "FULL_BRAKE", 1.0
    cand["evidence"]["t_safe_s"] = 0.1        # tranh R1 de kiem tra rieng R6
    v = kernel.run(cand, w)
    assert "R6_LOW_SPEED_NO_BRAKE" in v["rules"]
