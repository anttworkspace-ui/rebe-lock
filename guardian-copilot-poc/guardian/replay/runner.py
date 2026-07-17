"""Chay toan bo thu vien kich ban qua pipeline that, kiem chung ky vong, in bang.

    python -m guardian.replay.runner            # chay tat ca
    python -m guardian.replay.runner drowsy     # loc theo ten

Moi kich ban chay qua dung pipeline production (3 thread, CAN that, Safety Kernel that),
khong phai duong tat. Log JSONL ghi ra logs/replay_<scenario>.jsonl.
"""
import sys

import numpy as np

from guardian.perception.engine import PerceptionEngine
from guardian.pipeline import GuardianPipeline
from guardian.replay.scenarios import all_scenarios
from guardian.telemetry.logger import DecisionLogger


def run_scenario(sc, verbose=False) -> dict:
    engine = PerceptionEngine()
    it = iter(sc.frames)

    def perception_fn():
        try:
            return engine.process(next(it))
        except StopIteration:
            return None

    logger = DecisionLogger(f"logs/replay_{sc.name}.jsonl")
    pipe = GuardianPipeline(perception_fn, logger=logger, scenario_name=sc.name)
    stats = pipe.run(verbose=verbose)

    actions = [r["verdict"]["final_action"] for r in pipe.records]
    rules = {x.split("(")[0] for r in pipe.records for x in r["verdict"]["rules"]}
    fast = np.array(pipe.stage_latency["fast_path"] or [0.0])
    proc = np.array(pipe.stage_latency["processing"] or [0.0])

    fails = []
    for a in sc.must_include:
        if a not in actions:
            fails.append(f"thieu {a}")
    for a in sc.must_not:
        if a in actions:
            fails.append(f"khong duoc co {a}")
    for r in sc.rules_expect:
        if r not in rules:
            fails.append(f"rule {r} khong kich hoat")

    logger.close({"actions": sorted(set(actions)), "rules": sorted(rules),
                  "fast_path_p99_ms": float(np.percentile(fast, 99)), "fails": fails})
    return {"name": sc.name, "frames": stats["frames"], "transitions": stats["transitions"],
            "actions": sorted(set(actions)), "rules": sorted(rules),
            "p50": float(np.percentile(fast, 50)), "p99": float(np.percentile(fast, 99)),
            "proc_p99": float(np.percentile(proc, 99)), "proc_max": float(proc.max()),
            "fails": fails, "pipe": pipe}


def main(flt: str | None = None):
    scs = [s for s in all_scenarios() if not flt or flt in s.name]
    print("=" * 96)
    print(f"GUARDIAN REPLAY FRAMEWORK — {len(scs)} kịch bản, chạy qua pipeline 3-thread thật")
    print("=" * 96)
    rows, n_ok = [], 0
    for sc in scs:
        r = run_scenario(sc, verbose=bool(flt))
        ok = not r["fails"]
        n_ok += ok
        rows.append((sc, r, ok))
        print(f"\n[{'PASS' if ok else 'FAIL'}] {sc.name}")
        print(f"       {sc.description}")
        print(f"       frames={r['frames']:3d}  actions={r['actions']}")
        print(f"       rules={r['rules']}")
        print(f"       Fast Path p50={r['p50']:.2f}ms p99={r['p99']:.2f}ms  |  "
              f"tính toán thuần p99={r['proc_p99']:.2f}ms max={r['proc_max']:.2f}ms")
        if r["fails"]:
            print(f"       ✗ {r['fails']}")

    print("\n" + "=" * 96)
    print(f"KẾT QUẢ: {n_ok}/{len(scs)} kịch bản PASS")
    all_p99 = [r["p99"] for _, r, _ in rows]
    all_proc = [r["proc_max"] for _, r, _ in rows]
    print(f"Fast Path p99 xấu nhất (wall, gồm chờ hàng đợi): {max(all_p99):.2f}ms / budget 100ms")
    print(f"Thời gian TÍNH TOÁN xấu nhất (không tính chờ)  : {max(all_proc):.2f}ms")
    print("Chênh lệch = frame nằm chờ trong queue: đây là giới hạn scheduler của máy dev 1 core,")
    print("không phải chi phí thuật toán. Trên Jetson Orin NX (8 core) khoản chờ này biến mất.")
    print("Log JSONL: logs/replay_<scenario>.jsonl")
    return 0 if n_ok == len(scs) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
