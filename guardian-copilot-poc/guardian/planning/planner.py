"""Planning Engine (Fast Path, Muc 6.2) — cost-based, KHONG dung AI.

Thay vi if/else, Planning luong hoa rui ro cho tung hanh dong roi chon nho nhat:

    Risk(a) = w_ttc / TTC_eff(a) * (1 + severity) + action_cost(a) + uncertainty(a)
    a* = argmin_{a in A} Risk(a)

trong do:
  severity   = w_fatigue*Fatigue + w_road*Road + w_health*Health   (Muc 6.2)
  TTC_eff(a) = TTC cong bien an toan con lai sau khi thuc hien a
  action_cost = chi phi comfort / rui ro bi tong tu sau cua chinh hanh dong do

Ket qua van deterministic (khong hoc may, khong sampling) va chi phi gan bang 0:
vai phep tinh so hoc tren 4 candidate. Tsafe adaptive duoc giu de Safety Kernel
dung cho R1 va de log giai thich.
"""
import math

from guardian.config.loader import CFG

ACTIONS = ["NONE", "GRADUATED_WARNING", "PARTIAL_BRAKE_HORN", "FULL_BRAKE"]
BRAKE_FRACTION = {"NONE": 0.0, "GRADUATED_WARNING": 0.0,
                  "PARTIAL_BRAKE_HORN": 0.6, "FULL_BRAKE": 1.0}


def _fatigue_level(world: dict) -> float:
    s = world["driver"]["driver_state"]
    return {"ALERT": 0.0, "FATIGUE_WARNING": 0.6, "FATIGUE_CRITICAL": 1.0}.get(s, 0.0)


def t_safe(world: dict) -> float:
    """Nguong an toan thich ung: duong uot / tai xe met / ABS yeu deu keo len som hon."""
    p = CFG.planning
    road = 1.0 if world["road"]["surface"] == "wet" else 0.0
    abs_bad = 0.0 if world["vehicle_health"]["abs"] == "healthy" else 1.0
    ts = p.t0 + p.k_road * road + p.k_fatigue * _fatigue_level(world) + p.k_abs * abs_bad
    if not world.get("camera_ok", True):
        ts *= CFG.safety_kernel.camera_lost_tsafe_multiplier      # R4
    lead = world.get("lead")
    if lead:
        ts *= p.class_priority.get(lead["cls"], 1.0)              # nguoi di bo -> canh bao som hon
    return ts


def stopping_distance(v_mps: float, friction: float, fraction: float = 1.0) -> float:
    a = CFG.planning.a_max_dry * friction * max(fraction, 1e-6)
    return (v_mps ** 2) / (2 * a)


def _residual_gap(world: dict, fraction: float) -> float:
    """Khoang cach con lai (m) sau khi ap dung phanh o muc `fraction`.
    >0 = tranh duoc va cham, <=0 = van va cham."""
    lead = world.get("lead")
    if not lead:
        return float("inf")
    d = lead["position"][0]
    closing = max(-lead["velocity"][0], 0.0)
    if closing <= 1e-3:
        return float("inf")
    if fraction <= 1e-6:
        return d - closing * min(world["ttc"], 10.0)
    a = CFG.planning.a_max_dry * world["road"]["friction"] * fraction
    return d - (closing ** 2) / (2 * a)


def _impact_speed(world: dict, fraction: float) -> float:
    """Van toc tuong doi con lai TAI THOI DIEM va cham (m/s), sau khi phanh o muc `fraction`.
    0 = tranh duoc va cham. Day la dai luong vat ly dung de luong hoa hau qua:
        v_impact^2 = v_closing^2 - 2*a*d      (cong thuc dong hoc)
    Phanh manh hon => v_impact nho hon => nang luong va cham thap hon, luon don dieu.
    """
    lead = world.get("lead")
    if not lead:
        return 0.0
    d = max(lead["position"][0], 0.0)
    closing = max(-lead["velocity"][0], 0.0)
    if closing <= 1e-3:
        return 0.0
    a = CFG.planning.a_max_dry * world["road"]["friction"] * fraction
    return math.sqrt(max(0.0, closing ** 2 - 2 * a * d))


def _p_react(world: dict) -> float:
    """Xac suat canh bao co tac dung: tai xe met hoac TTC ngan hon reaction time
    thi canh bao gan nhu vo dung. Day la ly do Guardian khong chi 'keu bip bip'."""
    r = CFG.planning.driver_reaction
    if world["ttc"] < r["reaction_time_s"]:
        return 0.0
    return r["p_react_base"] * (1.0 - _fatigue_level(world))


def _risk(world: dict, action: str) -> dict:
    p = CFG.planning
    w = p.risk_weights
    severity = (w["w_fatigue"] * _fatigue_level(world)
                + w["w_road"] * (1.0 if world["road"]["surface"] == "wet" else 0.0)
                + w["w_health"] * (0.0 if world["vehicle_health"]["abs"] == "healthy" else 1.0))

    ttc = world["ttc"]
    urgency = 0.0 if math.isinf(ttc) else math.exp(-ttc / w["tau_s"])

    lead = world.get("lead")
    closing = max(-lead["velocity"][0], 1e-3) if lead else 1e-3

    if action == "GRADUATED_WARNING":
        # canh bao khong tu phanh: hieu qua = xac suat tai xe kip phan ung
        impact = _impact_speed(world, 0.0) * (1.0 - _p_react(world))
    else:
        impact = _impact_speed(world, BRAKE_FRACTION[action])
    impact_norm = min(impact / closing, 1.0) if closing > 1e-3 else 0.0

    collision = w["w_impact"] * impact_norm * urgency * (1.0 + severity)

    # Comfort/rear-end cost tat dan khi tinh huong khan cap:
    # o 0.1s truoc va cham thi khong ai quan tam den do em ai.
    comfort_decay = 1.0 - urgency ** 2
    cost = p.action_cost[action]
    if action == "FULL_BRAKE":
        gap = _residual_gap(world, 1.0)
        if not math.isinf(gap) and gap < p.d_min:
            cost += w["rear_end_penalty"]
    cost *= comfort_decay

    # Phat "khong hanh dong" khi vi tri con mo ho — nhung chi khi co suc ep thoi gian:
    # doi tuong cach 100m ma covariance lon thi khong phai ly do de canh bao.
    unc = world.get("lead_uncertainty_m") or 0.0
    uncertainty = w["uncertainty_coeff"] * unc * urgency if action == "NONE" else 0.0

    total = collision + cost + uncertainty
    return {"action": action, "risk": round(total, 4),
            "collision_term": round(collision, 4), "action_cost": round(cost, 4),
            "uncertainty_term": round(uncertainty, 4),
            "impact_speed_mps": round(impact, 2), "urgency": round(urgency, 3)}


def plan(world: dict) -> dict:
    """Candidate Actions -> Estimate Risk -> Choose Lowest Risk Action.
    Ket qua CHUA duoc phep xuong xe: phai qua Safety Kernel truoc."""
    ts = t_safe(world)
    scored = [_risk(world, a) for a in ACTIONS]
    best = min(scored, key=lambda r: r["risk"])

    lead = world.get("lead")
    v = world["ego_speed_mps"]
    gap_full = _residual_gap(world, 1.0)
    return {
        "action": best["action"],
        "brake_intensity": BRAKE_FRACTION[best["action"]],
        "risk_table": scored,
        "chosen_risk": best["risk"],
        "evidence": {
            "ttc_s": None if math.isinf(world["ttc"]) else round(world["ttc"], 2),
            "t_safe_s": round(ts, 2),
            "ego_speed_mps": round(v, 1),
            "stopping_distance_m": round(stopping_distance(v, world["road"]["friction"]), 1),
            "distance_m": round(lead["position"][0], 1) if lead else None,
            "residual_gap_full_brake_m": None if math.isinf(gap_full) else round(gap_full, 1),
            "lead_class": lead["cls"] if lead else None,
            "lead_uncertainty_m": round(world.get("lead_uncertainty_m") or 0.0, 2),
            "driver_state": world["driver"]["driver_state"],
            "road": world["road"]["surface"],
            "abs": world["vehicle_health"]["abs"],
        },
    }
