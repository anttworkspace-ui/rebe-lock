"""Digital Cockpit HMI (Vertical 2): Priority Matrix chong alert fatigue.

Khop bang trong proposal Muc 8.1. Tren xe that: Android Automotive OS +
Jetpack Compose + VHAL + TTS tieng Viet; PoC nay la state machine + terminal render
de chung minh logic uu tien (cang nguy hiem UI cang don gian).
"""
PRIORITY_MATRIX = {
    "NORMAL":    {"cluster": "XANH",        "voice": "im lặng",        "hud": "tắt",            "action": None},
    "ATTENTIVE": {"cluster": "XANH NHẠT",   "voice": "nhắc nhẹ 1 lần", "hud": "highlight nhẹ",  "action": None},
    "FATIGUE":   {"cluster": "VÀNG",        "voice": "cảnh báo rõ",    "hud": "highlight rõ",   "action": "gợi ý nghỉ"},
    "HIGH_RISK": {"cluster": "CAM",         "voice": "cảnh báo khẩn",  "hud": "fullscreen warn","action": "pre-charge phanh"},
    "EMERGENCY": {"cluster": "ĐỎ NHẤP NHÁY","voice": "alarm",          "hud": "emergency UI",   "action": "Fast Path kích hoạt"},
}

_ACTION_TO_STATE = {
    "NONE": "NORMAL",
    "GRADUATED_WARNING": "ATTENTIVE",
    "PARTIAL_BRAKE_HORN": "HIGH_RISK",
    "FULL_BRAKE": "HIGH_RISK",
    "EMERGENCY_STOP": "EMERGENCY",
}


def driving_state(final_action: str, driver_state: str) -> str:
    state = _ACTION_TO_STATE.get(final_action, "NORMAL")
    if state in ("NORMAL", "ATTENTIVE") and driver_state in ("FATIGUE_WARNING", "FATIGUE_CRITICAL"):
        state = "FATIGUE"
    return state


def render(final_action: str, driver_state: str, explanation: str | None = None) -> str:
    state = driving_state(final_action, driver_state)
    cfg = PRIORITY_MATRIX[state]
    lines = [f"┌─ HMI [{state}] cluster={cfg['cluster']} voice={cfg['voice']} hud={cfg['hud']}"]
    if cfg["action"]:
        lines.append(f"│  hành động HMI: {cfg['action']}")
    if explanation and state != "EMERGENCY":   # Emergency UI toi gian: khong hien text dai
        lines.append(f"│  🔊 \"{explanation}\"")
    if state == "EMERGENCY":
        lines.append("│  [ GỌI CỨU THƯƠNG ]  vị trí hiện tại: <GPS>  (UI tối giản)")
    lines.append("└─")
    return "\n".join(lines)
