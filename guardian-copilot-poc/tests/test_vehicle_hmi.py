import pytest

from guardian.hmi.priority import PRIORITY_MATRIX, driving_state, render
from guardian.vehicle.can_bus import ACTION_CODE, GuardianCanBus


@pytest.fixture
def bus():
    b = GuardianCanBus(channel="test_vcan")
    yield b
    b.shutdown()


def test_can_round_trip_preserves_command(bus):
    bus.send_command("FULL_BRAKE", 0.75, 1.23)
    ecu = bus.ecu_receive()
    assert ecu["action"] == "FULL_BRAKE"
    assert ecu["brake_intensity"] == pytest.approx(0.75, abs=0.01)
    assert ecu["ttc_s"] == pytest.approx(1.23, abs=0.01)


def test_can_frame_is_exactly_8_bytes(bus):
    for action in ACTION_CODE:
        bus.send_command(action, 0.5, 2.0)
        ecu = bus.ecu_receive()
        assert len(bytes.fromhex(ecu["raw"])) == 8


def test_ecu_filters_out_telemetry_frames(bus):
    bus.send_telemetry(13.9)                 # id 0x1A0, ECU khong duoc doc nham
    bus.send_command("GRADUATED_WARNING", 0.0, 3.0)
    ecu = bus.ecu_receive()
    assert ecu["action"] == "GRADUATED_WARNING"


def test_can_handles_infinite_ttc(bus):
    bus.send_command("NONE", 0.0, float("inf"))
    assert bus.ecu_receive()["action"] == "NONE"


def test_hmi_priority_matrix_covers_all_states():
    for a in ["NONE", "GRADUATED_WARNING", "PARTIAL_BRAKE_HORN", "FULL_BRAKE", "EMERGENCY_STOP"]:
        assert driving_state(a, "ALERT") in PRIORITY_MATRIX


def test_hmi_fatigue_shows_rest_suggestion_even_without_braking():
    assert driving_state("NONE", "FATIGUE_CRITICAL") == "FATIGUE"
    assert PRIORITY_MATRIX["FATIGUE"]["action"] == "gợi ý nghỉ"


def test_emergency_ui_is_minimal_no_long_text():
    """Cang nguy hiem UI cang don gian: Emergency khong hien cau giai thich dai."""
    out = render("EMERGENCY_STOP", "FATIGUE_CRITICAL", "một câu giải thích rất dài")
    assert "một câu giải thích rất dài" not in out
    assert "GỌI CỨU THƯƠNG" in out


def test_normal_state_is_silent():
    cfg = PRIORITY_MATRIX[driving_state("NONE", "ALERT")]
    assert cfg["voice"] == "im lặng" and cfg["hud"] == "tắt"
