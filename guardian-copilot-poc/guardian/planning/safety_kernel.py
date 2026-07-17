"""Safety Kernel (Muc 6.3) — Rule Engine deterministic, khong AI, khong xac suat.

Kien truc: moi luat la mot class doc lap, dang ky vao kernel theo tier arbitration
bat bien (EMERGENCY > HUMAN_OVERRIDE > PLANNING > COMFORT). Them luat moi =
them 1 class, khong sua kernel. Kernel chay tuan tu; luat `terminal` dung ngay.

    SafetyKernel.run(candidate, world)
        -> ValidCommandRule   (PLANNING tier, terminal khi lenh AI la)
        -> HumanOverrideRule  (HUMAN_OVERRIDE tier, terminal)
        -> EmergencyRule      (EMERGENCY tier, terminal)  [R1]
        -> ConfidenceRule     (PLANNING tier, modifier)   [R5]
        -> CameraLostRule     (PLANNING tier, modifier)   [R4]
        -> AbsClampRule       (COMFORT tier, modifier)    [R2]
"""
from dataclasses import dataclass, field

from guardian.config.loader import CFG

VALID_ACTIONS = {"NONE", "GRADUATED_WARNING", "PARTIAL_BRAKE_HORN",
                 "FULL_BRAKE", "EMERGENCY_STOP"}

TIER = {name: i for i, name in enumerate(CFG.safety_kernel.arbitration)}


@dataclass
class Decision:
    action: str
    brake_intensity: float
    approved: bool = True
    terminal: bool = False
    reason: str = "Verified"
    rules: list = field(default_factory=list)

    def to_verdict(self) -> dict:
        return {"approved": self.approved, "final_action": self.action,
                "brake_intensity": round(self.brake_intensity, 2),
                "rules": self.rules or ["PASS"], "reason": self.reason}


class Rule:
    """Luat co ban. tier quyet dinh thu tu arbitration, id de log."""
    id = "RULE"
    tier = "PLANNING"

    def apply(self, d: Decision, world: dict, ctx: dict) -> Decision:
        return d


class ValidCommandRule(Rule):
    """AI co the sinh lenh la/ngoai mien -> Safety Kernel tu choi, ve fallback."""
    id = "REJECT_INVALID_COMMAND"
    tier = "PLANNING"

    def apply(self, d, world, ctx):
        cand = ctx["candidate"]
        if cand["action"] not in VALID_ACTIONS or not (0.0 <= cand["brake_intensity"] <= 1.0):
            d.approved, d.terminal = False, True
            d.action, d.brake_intensity = "GRADUATED_WARNING", 0.0
            d.rules.append(self.id)
            d.reason = (f"Lenh AI khong hop le: {cand['action']} "
                        f"intensity={cand['brake_intensity']} -> fallback Warning.")
        return d


class HumanOverrideRule(Rule):
    """R3: tai xe dap phanh/vo lang -> huy moi auto-action ngay lap tuc."""
    id = "R3_HUMAN_OVERRIDE"
    tier = "HUMAN_OVERRIDE"

    def apply(self, d, world, ctx):
        if ctx.get("human_override"):
            d.approved, d.terminal = False, True
            d.action, d.brake_intensity = "NONE", 0.0
            d.rules.append(self.id)
            d.reason = "Tai xe override: huy moi auto-action."
        return d


class EmergencyRule(Rule):
    """R1: TTC < ratio*Tsafe -> override moi quyet dinh -> Emergency Stop."""
    id = "R1_EMERGENCY_OVERRIDE"
    tier = "EMERGENCY"

    def apply(self, d, world, ctx):
        ts = ctx["t_safe"]
        ttc = world["ttc"]
        ratio = CFG.safety_kernel.emergency_ttc_ratio
        if ttc < ratio * ts:
            cap = CFG.safety_kernel.abs_capability[world["vehicle_health"]["abs"]]
            d.action, d.brake_intensity = "EMERGENCY_STOP", cap
            d.approved, d.terminal = True, True
            d.rules.append(self.id)
            d.reason = f"TTC={ttc:.2f}s < {ratio}*Tsafe={ratio*ts:.2f}s"
        return d


class ConfidenceRule(Rule):
    """R5: confidence NHAN DANG VAT THE (da hieu chinh) duoi san -> khong auto-brake.

    Vi du trong proposal: vat the 51% nguoi / 49% bien quang cao. Fail-safe la
    canh bao + tang khoang cach, nhuong quyet dinh cuoi cho tai xe — KHONG phanh gap
    dua tren mot du doan mo ho. Luu y dung confidence cua doi tuong (perception),
    khong phai confidence trang thai tai xe.
    """
    id = "R5_LOW_CONFIDENCE"
    tier = "PLANNING"

    def apply(self, d, world, ctx):
        if d.action not in ("FULL_BRAKE", "PARTIAL_BRAKE_HORN"):
            return d
        lead = world.get("lead")
        if not lead:
            return d
        conf = lead["confidence"]          # da qua temperature scaling o World Model
        if conf < CFG.safety_kernel.confidence_floor:
            d.action, d.brake_intensity = "GRADUATED_WARNING", 0.0
            d.rules.append(f"{self.id}({conf:.2f})")
        return d


class CameraLostRule(Rule):
    """R4: mat camera -> khong phanh tu dong dua tren vision, tang Tsafe."""
    id = "R4_CAMERA_LOST"
    tier = "PLANNING"

    def apply(self, d, world, ctx):
        if not world.get("camera_ok", True) and d.action in ("FULL_BRAKE", "PARTIAL_BRAKE_HORN"):
            d.action, d.brake_intensity = "GRADUATED_WARNING", 0.0
            d.rules.append(self.id)
        return d


class AbsClampRule(Rule):
    """R2: khong yeu cau luc phanh vuot kha nang ABS hien tai."""
    id = "R2_CLAMP"
    tier = "COMFORT"

    def apply(self, d, world, ctx):
        cap = CFG.safety_kernel.abs_capability[world["vehicle_health"]["abs"]]
        if d.brake_intensity > cap:
            d.rules.append(f"{self.id}_{d.brake_intensity:.2f}->{cap:.2f}")
            d.brake_intensity = cap
        return d


DEFAULT_RULES = [ValidCommandRule(), HumanOverrideRule(), EmergencyRule(),
                 ConfidenceRule(), CameraLostRule(), AbsClampRule()]


class SafetyKernel:
    def __init__(self, rules: list[Rule] | None = None):
        # sap theo tier arbitration bat bien; trong cung tier giu thu tu dang ky
        self.rules = sorted(rules or DEFAULT_RULES, key=lambda r: TIER[r.tier])

    def register(self, rule: Rule):
        """Mo rong: them luat moi khong can sua kernel."""
        self.rules.append(rule)
        self.rules.sort(key=lambda r: TIER[r.tier])
        return self

    def run(self, candidate: dict, world: dict, human_override: bool = False) -> dict:
        ctx = {"candidate": candidate, "human_override": human_override,
               "t_safe": candidate["evidence"]["t_safe_s"]}
        d = Decision(action=candidate["action"],
                     brake_intensity=candidate["brake_intensity"])
        for rule in self.rules:
            d = rule.apply(d, world, ctx)
            if d.terminal:
                break
        return d.to_verdict()


_DEFAULT_KERNEL = SafetyKernel()


def verify(candidate: dict, world: dict, human_override: bool = False) -> dict:
    """API tuong thich: dung kernel mac dinh."""
    return _DEFAULT_KERNEL.run(candidate, world, human_override)
