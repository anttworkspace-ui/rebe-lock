"""Benchmark: do latency tung module, FPS, RAM, CPU — xuat bang + JSON.

    python -m guardian.benchmark

Day la bang so lieu de dan truc tiep vao write-up/slide: khong phai uoc luong,
ma la do tren may that voi pipeline that.
"""
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from guardian.perception.engine import PerceptionEngine
from guardian.perception.infer_onnx import OnnxDrowsinessDetector
from guardian.pipeline import GuardianPipeline
from guardian.planning.planner import plan
from guardian.planning.safety_kernel import SafetyKernel
from guardian.replay.scenarios import all_scenarios
from guardian.telemetry.logger import model_fingerprint
from guardian.world_model.world import WorldModel

BUDGET_MS = {"perception": 35.0, "world_model": 3.0, "planning": 1.0,
             "safety": 0.1, "can": 8.0, "queue_wait": 50.0, "processing": 60.0,
             "fast_path": 100.0, "slow_path": 2000.0}


def _stats(a: np.ndarray) -> dict:
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max())}


def bench_micro() -> dict:
    """Micro-benchmark tung module rieng le, tach khoi nhieu cua pipeline."""
    out = {}

    det = OnnxDrowsinessDetector(str(Path(__file__).resolve().parents[1]
                                     / "models/drowsiness_cnn.onnx"))
    x = np.full(30, 0.3)
    for _ in range(50):
        det.predict(x)
    lat = []
    for _ in range(1000):
        t = time.perf_counter()
        det.predict(x)
        lat.append((time.perf_counter() - t) * 1000)
    out["onnx_cnn_inference"] = _stats(np.array(lat))

    eng = PerceptionEngine()
    raw = {"ear": 0.3, "ego_speed": 13.9, "detections": [{"px": 30, "py": 0,
           "cls": "vehicle", "confidence": 0.95}]}
    for _ in range(50):
        eng.process(raw)
    lat = []
    for _ in range(500):
        t = time.perf_counter()
        eng.process(raw)
        lat.append((time.perf_counter() - t) * 1000)
    out["perception_full"] = _stats(np.array(lat))

    wm = WorldModel()
    wm.update_from_can(13.9)
    for n_obj in (1, 5, 20):
        dets = [{"px": 30 + 2 * i, "py": (i % 3) - 1, "cls": "vehicle",
                 "confidence": 0.9} for i in range(n_obj)]
        for _ in range(20):
            wm.update_from_detections(dets)
        lat = []
        for _ in range(500):
            t = time.perf_counter()
            wm.update_from_detections(dets)
            lat.append((time.perf_counter() - t) * 1000)
        out[f"world_model_{n_obj}obj"] = _stats(np.array(lat))

    snap = wm.snapshot()
    lat = []
    for _ in range(2000):
        t = time.perf_counter()
        plan(snap)
        lat.append((time.perf_counter() - t) * 1000)
    out["planning_argmin"] = _stats(np.array(lat))

    cand = plan(snap)
    kernel = SafetyKernel()
    lat = []
    for _ in range(2000):
        t = time.perf_counter()
        kernel.run(cand, snap)
        lat.append((time.perf_counter() - t) * 1000)
    out["safety_kernel"] = _stats(np.array(lat))
    return out


def bench_pipeline() -> dict:
    """Do latency tren pipeline 3-thread that, gop moi kich ban."""
    agg = {}
    for sc in all_scenarios():
        eng = PerceptionEngine()
        it = iter(sc.frames)

        def fn():
            try:
                return eng.process(next(it))
            except StopIteration:
                return None

        pipe = GuardianPipeline(fn, scenario_name=sc.name)
        pipe.run(verbose=False)
        for k, v in pipe.stage_latency.items():
            agg.setdefault(k, []).extend(v)
    return {k: _stats(np.array(v)) for k, v in agg.items() if v}


def main():
    print("=" * 92)
    print("GUARDIAN BENCHMARK — máy dev, CPU-only")
    print("=" * 92)
    fp = model_fingerprint()
    print(f"Model: {fp['name']} {fp['version']} sha256={fp['sha256']} "
          f"({fp.get('size_bytes', 0)} bytes)")
    print(f"CPU cores: {os.cpu_count()}")

    print("\n── Micro-benchmark từng module (tách khỏi pipeline) ──")
    print(f"{'module':<24}{'p50 ms':>10}{'p95 ms':>10}{'p99 ms':>10}{'max ms':>10}{'runs':>8}")
    micro = bench_micro()
    for k, v in micro.items():
        print(f"{k:<24}{v['p50']:>10.4f}{v['p95']:>10.4f}{v['p99']:>10.4f}"
              f"{v['max']:>10.4f}{v['n']:>8}")

    print("\n── Pipeline 3-thread, gộp toàn bộ 9 kịch bản replay ──")
    print(f"{'stage':<24}{'p50 ms':>10}{'p99 ms':>10}{'max ms':>10}{'budget':>10}{'verdict':>10}")
    pipe = bench_pipeline()
    order = ["perception", "world_model", "planning", "safety", "can",
             "queue_wait", "processing", "fast_path", "slow_path"]
    ok_all = True
    for k in order:
        if k not in pipe:
            continue
        v = pipe[k]
        b = BUDGET_MS[k]
        ok = v["p99"] <= b
        ok_all &= ok
        print(f"{k:<24}{v['p50']:>10.3f}{v['p99']:>10.3f}{v['max']:>10.3f}"
              f"{b:>10.1f}{'PASS' if ok else 'FAIL':>10}")

    fps = 1000.0 / pipe["fast_path"]["p50"] if pipe.get("fast_path") else 0
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    print(f"\nThroughput Fast Path (nếu chạy liên tục): {fps:,.0f} FPS-equivalent")
    print(f"Peak RSS: {ram:.1f} MB | CPU time: {cpu:.1f}s")
    print(f"Ngân sách Fast Path <100ms: {'ĐẠT' if ok_all else 'KHÔNG ĐẠT'}")

    Path("logs").mkdir(exist_ok=True)
    with open("logs/benchmark.json", "w") as f:
        json.dump({"model": fp, "micro": micro, "pipeline": pipe,
                   "peak_rss_mb": ram, "budget_ms": BUDGET_MS}, f, indent=2)
    print("Chi tiết: logs/benchmark.json")


if __name__ == "__main__":
    main()
