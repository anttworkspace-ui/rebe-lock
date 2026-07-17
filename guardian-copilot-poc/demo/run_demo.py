"""GuardianCo-Pilot — demo end-to-end tren pipeline 3-thread that.

    python demo/run_demo.py            # kich ban chinh, chay theo nhip thoi gian that
    python demo/run_demo.py --fast     # fast-forward
    python demo/run_demo.py --scenario wet_road_early_intervention

Luong: Sensor(replay) -> Perception(PERCLOS + CNN-ONNX) -> World Model(Kalman/track)
       -> Planning(Risk argmin) -> Safety Kernel(Rule Engine) -> CAN -> HMI + LLM tieng Viet
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardian.perception.engine import PerceptionEngine
from guardian.pipeline import GuardianPipeline
from guardian.planning.planner import plan
from guardian.planning.safety_kernel import verify
from guardian.replay.scenarios import all_scenarios
from guardian.telemetry.logger import DecisionLogger, model_fingerprint
from guardian.world_model.world import WorldModel


def showcase_safety_kernel():
    print("\n" + "=" * 84)
    print("SAFETY KERNEL — 3 tình huống chứng minh 'AI đề xuất, Kernel mới quyết định'")
    print("=" * 84)

    def world(d_final, closing=8.0, conf=0.95, abs_h="healthy", driver="ALERT"):
        wm = WorldModel()
        wm.update_from_can(13.9)
        wm.vehicle_health["abs"] = abs_h
        d0 = d_final + closing * wm.dt * 19
        for k in range(20):
            wm.update_from_detections([{"px": d0 - closing * wm.dt * k, "py": 0.0,
                                        "cls": "vehicle", "confidence": conf}])
        wm.update_driver({"driver_state": driver, "p_drowsy": 0.9})
        return wm.snapshot()

    print("\n[A] Lệnh AI không hợp lệ (mô phỏng model lỗi / bị tấn công)")
    w = world(60.0)
    rogue = {"action": "STEER_LEFT_FULL", "brake_intensity": 2.5, "evidence": {"t_safe_s": 2.0}}
    v = verify(rogue, w)
    print(f"    AI gửi xuống : {rogue['action']} intensity={rogue['brake_intensity']}")
    print(f"    Kernel       : approved={v['approved']} → {v['final_action']}")
    print(f"    Lý do        : {v['reason']}")

    print("\n[B] ABS suy giảm → R2 kẹp lực phanh về đúng khả năng phần cứng")
    w = world(9.0, abs_h="degraded")
    c = plan(w)
    v = verify(c, w)
    print(f"    TTC={w['ttc']:.2f}s | Planning đề xuất: {c['action']} i={c['brake_intensity']}")
    print(f"    Kernel       : {v['final_action']} i={v['brake_intensity']} rules={v['rules']}")

    print("\n[C] Vật thể mơ hồ 52/48 → R5: cảnh báo, KHÔNG phanh gấp theo dự đoán yếu")
    w = world(9.0, conf=0.52)
    c = plan(w)
    v = verify(c, w)
    print(f"    TTC={w['ttc']:.2f}s | confidence(đã hiệu chỉnh)={w['lead']['confidence']}")
    print(f"    Planning đề xuất: {c['action']} → Kernel: {v['final_action']} rules={v['rules']}")


def showcase_risk_table():
    print("\n" + "=" * 84)
    print("PLANNING — Risk(a) → argmin, không phải if/else")
    print("=" * 84)
    wm = WorldModel()
    wm.update_from_can(13.9)
    d0 = 9.0 + 8.0 * wm.dt * 19
    for k in range(20):
        wm.update_from_detections([{"px": d0 - 8.0 * wm.dt * k, "py": 0.0,
                                    "cls": "vehicle", "confidence": 0.95}])
    wm.update_driver({"driver_state": "FATIGUE_CRITICAL", "p_drowsy": 0.9})
    w = wm.snapshot()
    c = plan(w)
    print(f"\nTTC={w['ttc']:.2f}s, tài xế buồn ngủ, đường khô, v={w['ego_speed_mps']*3.6:.0f}km/h")
    print(f"{'action':<22}{'risk':>9}{'collision':>11}{'cost':>9}{'uncert':>9}{'v_impact':>10}{'urgency':>9}")
    for r in c["risk_table"]:
        mark = " ←" if r["action"] == c["action"] else ""
        print(f"{r['action']:<22}{r['risk']:>9.3f}{r['collision_term']:>11.3f}"
              f"{r['action_cost']:>9.3f}{r['uncertainty_term']:>9.3f}"
              f"{r['impact_speed_mps']:>10.2f}{r['urgency']:>9.3f}{mark}")
    chosen = next(r for r in c["risk_table"] if r["action"] == c["action"])
    none_r = next(r for r in c["risk_table"] if r["action"] == "NONE")
    warn_r = next(r for r in c["risk_table"] if r["action"] == "GRADUATED_WARNING")
    print(f"\n→ argmin = {c['action']} (risk {chosen['risk']:.3f})")
    print(f"  · Không hành động: v_impact={none_r['impact_speed_mps']:.1f}m/s → risk {none_r['risk']:.3f}")
    print(f"  · Chỉ cảnh báo   : risk {warn_r['risk']:.3f} — tài xế buồn ngủ thì cảnh báo gần như vô dụng")
    print(f"  · {c['action']}: triệt tiêu vận tốc va chạm (v_impact={chosen['impact_speed_mps']:.1f}m/s),")
    print(f"    chi phí comfort teo lại còn {chosen['action_cost']:.3f} vì urgency={chosen['urgency']:.2f}")
    print("  Không có một câu if/else nào quyết định điều này — chỉ là argmin trên hàm chi phí.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="drowsy_lead_braking")
    ap.add_argument("--fast", action="store_true", help="bỏ nhịp thời gian thực")
    args = ap.parse_args()

    sc = next((s for s in all_scenarios() if s.name == args.scenario), None)
    if sc is None:
        print(f"Không có kịch bản '{args.scenario}'. Có sẵn:")
        for s in all_scenarios():
            print(f"  - {s.name}: {s.description}")
        return 1

    fp = model_fingerprint()
    print("=" * 84)
    print("GUARDIAN CO-PILOT — Fast Path end-to-end (edge, không cloud)")
    print("=" * 84)
    print(f"Kịch bản : {sc.name} — {sc.description}")
    print(f"Model    : {fp['name']} {fp['version']} sha256={fp['sha256']}")
    print(f"Chế độ   : {'fast-forward' if args.fast else 'thời gian thực (15 FPS)'}")

    engine = PerceptionEngine()
    it = iter(sc.frames)

    def perception_fn():
        try:
            return engine.process(next(it))
        except StopIteration:
            return None

    logger = DecisionLogger(f"logs/demo_{sc.name}.jsonl")
    pipe = GuardianPipeline(perception_fn, logger=logger, scenario_name=sc.name,
                            realtime=not args.fast)
    stats = pipe.run(verbose=True)

    lat = {k: np.array(v) for k, v in pipe.stage_latency.items() if v}
    print("\n" + "=" * 84)
    print(f"{'stage':<16}{'p50 ms':>10}{'p99 ms':>10}{'max ms':>10}")
    for k in ["perception", "world_model", "planning", "safety", "can", "fast_path", "slow_path"]:
        if k in lat:
            a = lat[k]
            print(f"{k:<16}{np.percentile(a,50):>10.3f}{np.percentile(a,99):>10.3f}{a.max():>10.3f}")
    fp99 = np.percentile(lat["fast_path"], 99)
    print(f"\nFast Path p99 = {fp99:.2f}ms / ngân sách 100ms → {'ĐẠT' if fp99 < 100 else 'KHÔNG ĐẠT'}")
    print(f"{stats['frames']} frame, {stats['transitions']} lần đổi trạng thái, "
          f"{stats['wall_s']:.1f}s wall time")
    logger.close({"fast_path_p99_ms": float(fp99)})

    showcase_risk_table()
    showcase_safety_kernel()
    print(f"\nLog quyết định (JSONL, truy vết được): logs/demo_{sc.name}.jsonl")
    print("Chạy toàn bộ 9 kịch bản: python -m guardian.replay.runner")
    return 0


if __name__ == "__main__":
    sys.exit(main())
