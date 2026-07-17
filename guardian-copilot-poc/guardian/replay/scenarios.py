"""Replay framework: thu vien kich ban, moi kich ban co KY VONG kiem chung duoc.

Khong chi 1 demo dep. Moi kich ban dinh nghia:
  - chuoi tin hieu tho (EAR, detections, toc do, duong, camera, override)
  - must_include : hanh dong BAT BUOC phai xuat hien (khong duoc bo sot)
  - must_not     : hanh dong KHONG duoc phep xuat hien (chong false alarm)
  - rules_expect : rule Safety Kernel bat buoc phai kich hoat

Chay `python -m guardian.replay.runner` de chay toan bo va in bang pass/fail.
"""
from dataclasses import dataclass, field

import numpy as np

FPS = 15
DT = 1.0 / FPS


def _ear_alert(rng, n):
    return list(0.30 + rng.normal(0, 0.01, n))


def _ear_drowsy(rng, n):
    """Buon ngu TANG DAN theo thoi gian (nhu that), khong phai 1 lan nham mat.

    0-3s   : tinh tao (EAR ~0.30)
    3s+    : EAR nen tut dan + cac dot nham mat dai (microsleep) ngay cang day,
             du de PERCLOS vuot nguong critical va CNN bat duoc.
    """
    e = 0.30 + rng.normal(0, 0.01, n)
    onset = int(3.0 * FPS)
    for i in range(onset, n):
        prog = min(1.0, (i - onset) / (2.0 * FPS))     # 2s de chim han
        e[i] -= 0.05 * prog
    i = onset + 5
    while i < n - 10:
        length = int(rng.integers(9, 15))              # >= microsleep_frames (8)
        e[i:i + length] = rng.uniform(0.05, 0.12)
        i += length + int(rng.integers(2, 5))          # ho mat rat ngan roi lai nham
    return list(np.clip(e, 0.03, 0.45))


def _blinks(rng, n):
    """Tai xe TINH TAO nhung chop mat binh thuong 2-3 frame — khong duoc bao dong."""
    e = 0.30 + rng.normal(0, 0.01, n)
    for s in range(5, n - 4, 25):
        e[s:s + rng.integers(2, 4)] = rng.uniform(0.10, 0.16)
    return list(e)


@dataclass
class Scenario:
    name: str
    description: str
    frames: list
    must_include: list = field(default_factory=list)
    must_not: list = field(default_factory=list)
    rules_expect: list = field(default_factory=list)


def _lead(d, py=0.0, cls="vehicle", conf=0.95):
    return {"px": d, "py": py, "cls": cls, "confidence": conf}


def _drive(ear_fn, seconds=8, ego=13.9, lead_start=45.0, lead_decel=0.0,
           road="dry", camera_ok_after=None, override_after=None, extra_objs=None,
           seed=3):
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    ears = ear_fn(rng, n)
    frames, d, lead_v = [], lead_start, ego
    for i in range(n):
        t = i * DT
        if lead_decel and t >= 3.0:
            lead_v = max(2.0, lead_v - lead_decel * DT)
        d += (lead_v - ego) * DT
        objs = [_lead(max(0.3, d))]
        if extra_objs:
            objs += extra_objs(t, d)
        frames.append({
            "ear": ears[i], "ego_speed": ego, "detections": objs, "road": road,
            "camera_ok": True if camera_ok_after is None else t < camera_ok_after,
            "human_override": False if override_after is None else t >= override_after,
        })
    return frames


def all_scenarios() -> list[Scenario]:
    return [
        Scenario(
            "cruise_safe", "Xe chay binh thuong, xe truoc giu khoang cach — khong duoc canh bao",
            _drive(_ear_alert, seconds=6, lead_start=60.0, lead_decel=0.0),
            must_not=["GRADUATED_WARNING", "PARTIAL_BRAKE_HORN", "FULL_BRAKE", "EMERGENCY_STOP"],
        ),
        Scenario(
            "normal_blinks_no_false_alarm",
            "Tai xe tinh tao, chop mat binh thuong — KHONG duoc bao buon ngu (chong false alarm)",
            _drive(_blinks, seconds=8, lead_start=70.0),
            must_not=["FULL_BRAKE", "EMERGENCY_STOP"],
        ),
        Scenario(
            "drowsy_lead_braking",
            "Tai xe microsleep + xe truoc phanh gap — kich ban demo chinh",
            _drive(_ear_drowsy, seconds=8, lead_start=45.0, lead_decel=4.5),
            must_include=["FULL_BRAKE", "EMERGENCY_STOP"],
            rules_expect=["R1_EMERGENCY_OVERRIDE"],
        ),
        Scenario(
            "wet_road_early_intervention",
            "Duong uot: ma sat thap -> Tsafe cao hon -> can thiep som hon",
            _drive(_ear_alert, seconds=8, lead_start=40.0, lead_decel=3.5, road="wet"),
            must_include=["PARTIAL_BRAKE_HORN"],
        ),
        Scenario(
            "pedestrian_crossing",
            "Nguoi di bo cat ngang: class-priority 1.4x -> canh bao som hon xe",
            _drive(_ear_alert, seconds=6, lead_start=100.0,
                   extra_objs=lambda t, d: [_lead(max(0.5, 28 - 9.0 * t), py=0.4,
                                                  cls="person", conf=0.93)]),
            must_include=["FULL_BRAKE"],
        ),
        Scenario(
            "low_confidence_detection",
            "Vat the mo ho (51/49 nguoi vs bien quang cao) -> R5: canh bao, KHONG auto-brake",
            _drive(_ear_alert, seconds=6, lead_start=100.0,
                   extra_objs=lambda t, d: [_lead(max(0.5, 26 - 9.0 * t), py=0.3,
                                                  cls="person", conf=0.52)]),
            must_not=["FULL_BRAKE", "PARTIAL_BRAKE_HORN"],
            rules_expect=["R5_LOW_CONFIDENCE"],
        ),
        Scenario(
            "camera_loss_fallback",
            "Camera mat tin hieu giua chuyen -> R4: khong auto-brake bang vision",
            _drive(_ear_drowsy, seconds=8, lead_start=45.0, lead_decel=4.5,
                   camera_ok_after=3.0),
            rules_expect=["R4_CAMERA_LOST"],
        ),
        Scenario(
            "human_override",
            "Tai xe tu can thiep -> R3: huy moi auto-action ngay lap tuc",
            _drive(_ear_drowsy, seconds=8, lead_start=40.0, lead_decel=4.5,
                   override_after=4.0),
            rules_expect=["R3_HUMAN_OVERRIDE"],
        ),
        Scenario(
            "multi_object_cut_in",
            "Nhieu doi tuong: xe cat lan + xe phia truoc -> kiem tra data association",
            _drive(_ear_alert, seconds=8, lead_start=55.0, lead_decel=2.0,
                   extra_objs=lambda t, d: [
                       _lead(38 - 3.0 * t, py=max(0.2, 3.2 - 0.45 * t), cls="vehicle", conf=0.88)]),
            must_not=["EMERGENCY_STOP"],
        ),
    ]
