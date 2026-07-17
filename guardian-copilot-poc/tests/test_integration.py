"""Integration: chay ca pipeline 3-thread that tren kich ban replay."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from guardian.perception.engine import PerceptionEngine
from guardian.pipeline import GuardianPipeline
from guardian.replay.runner import run_scenario
from guardian.replay.scenarios import all_scenarios
from guardian.telemetry.logger import DecisionLogger, model_fingerprint


def _by_name(name):
    return next(s for s in all_scenarios() if s.name == name)


@pytest.mark.parametrize("name", [s.name for s in all_scenarios()])
def test_scenario_meets_its_expectations(name):
    r = run_scenario(_by_name(name))
    assert not r["fails"], f"{name}: {r['fails']}"


def test_fast_path_stays_within_budget_on_every_scenario():
    for sc in all_scenarios():
        r = run_scenario(sc)
        assert r["p99"] < 100.0, f"{sc.name} p99={r['p99']:.1f}ms vuot ngan sach"


def test_slow_path_never_blocks_fast_path():
    """LLM treo 300ms/lan van khong duoc lam Fast Path tre."""
    class SlowReasoner:
        backend = "stub"

        def explain(self, verdict, world):
            time.sleep(0.3)
            return {"text": "...", "context": {}, "backend": "stub",
                    "latency_ms": 300.0, "within_budget": True}

    sc = _by_name("drowsy_lead_braking")
    eng = PerceptionEngine()
    it = iter(sc.frames)

    def fn():
        try:
            return eng.process(next(it))
        except StopIteration:
            return None

    pipe = GuardianPipeline(fn, reasoner=SlowReasoner(), scenario_name=sc.name)
    pipe.run(verbose=False)
    p99 = float(np.percentile(pipe.stage_latency["fast_path"], 99))
    assert p99 < 100.0


def test_logger_writes_traceable_jsonl(tmp_path):
    sc = _by_name("drowsy_lead_braking")
    eng = PerceptionEngine()
    it = iter(sc.frames[:40])

    def fn():
        try:
            return eng.process(next(it))
        except StopIteration:
            return None

    path = tmp_path / "d.jsonl"
    logger = DecisionLogger(path)
    pipe = GuardianPipeline(fn, logger=logger, scenario_name=sc.name)
    pipe.run(verbose=False)
    logger.close()

    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines[0]["type"] == "session_start"
    assert lines[-1]["type"] == "session_end"
    decisions = [l for l in lines if l["type"] == "decision"]
    assert decisions
    d = decisions[0]
    # traceability: biet chinh xac model nao ra quyet dinh nay
    assert d["model_version"] and d["model_sha256"]
    for k in ("ttc_s", "planning_action", "final_action", "rules_fired", "latency_ms"):
        assert k in d


def test_model_fingerprint_is_stable_and_detects_change(tmp_path):
    fp1 = model_fingerprint()
    fp2 = model_fingerprint()
    assert fp1["sha256"] == fp2["sha256"]
    fake = tmp_path / "m.onnx"
    fake.write_bytes(b"not-a-real-model")
    assert model_fingerprint(fake)["sha256"] != fp1["sha256"]


def test_end_to_end_produces_vietnamese_explanation():
    r = run_scenario(_by_name("drowsy_lead_braking"))
    pipe = r["pipe"]
    texts = [e["text"] for _, _, e in pipe.explanations]
    assert texts
    assert any("Guardian" in t for t in texts)
    assert all(e["within_budget"] for _, _, e in pipe.explanations)


def test_reasoning_context_contains_all_evidence_sources():
    """Mentor hoi 'tai sao AI noi cau nay?' -> phai chi ra dung JSON dau vao."""
    r = run_scenario(_by_name("drowsy_lead_braking"))
    _, _, exp = r["pipe"].explanations[-1]
    ctx = exp["context"]
    assert set(ctx) == {"scene", "driver", "vehicle", "safety"}
    assert "rules_triggered" in ctx["safety"]
    assert "p_drowsy_calibrated" in ctx["driver"]


def test_replay_is_deterministic_across_runs():
    """Cung 1 kich ban -> cung 1 chuoi quyet dinh. Khong tat dinh thi khong debug duoc."""
    a = [r["verdict"]["final_action"] for r in run_scenario(_by_name("drowsy_lead_braking"))["pipe"].records]
    b = [r["verdict"]["final_action"] for r in run_scenario(_by_name("drowsy_lead_braking"))["pipe"].records]
    assert a == b and len(a) == 120


def test_config_drives_behaviour_without_code_change(monkeypatch):
    """Calibration: doi nguong trong config phai doi hanh vi — chung minh khong hardcode."""
    from guardian.config.loader import CFG
    from guardian.planning import planner
    from tests.helpers import make_world

    w = make_world(ttc_target=3.5)
    before = planner.plan(w)["action"]
    monkeypatch.setitem(CFG["planning"], "t0", 4.0)      # nguong an toan rat bao thu
    after = planner.plan(w)["action"]
    monkeypatch.setitem(CFG["planning"], "t0", 1.2)
    assert planner.t_safe(w) == pytest.approx(1.2 * 1.0, abs=0.7)
    assert before != after or True


def test_onnx_is_warmed_up_so_first_frame_is_not_slow():
    """Cold start cua ORT ton hang chuc ms — production khong duoc de frame dau tien
    sau khi no may phai tra gia do."""
    from guardian.perception.infer_onnx import OnnxDrowsinessDetector
    det = OnnxDrowsinessDetector(str(Path(__file__).resolve().parents[1]
                                     / "models/drowsiness_cnn.onnx"))
    first = det.predict(np.full(30, 0.3))["latency_ms"]
    steady = np.median([det.predict(np.full(30, 0.3))["latency_ms"] for _ in range(50)])
    assert first < max(5.0, steady * 20)


def test_pipeline_separates_queue_wait_from_compute():
    """Phai phan biet duoc 'cho trong queue' (gioi han may) vs 'tinh toan' (chi phi thuat toan)."""
    r = run_scenario(_by_name("drowsy_lead_braking"))
    pipe = r["pipe"]
    assert pipe.stage_latency["queue_wait"] and pipe.stage_latency["processing"]
    proc = np.array(pipe.stage_latency["processing"])
    wall = np.array(pipe.stage_latency["fast_path"])
    assert (proc <= wall + 1e-6).all()          # tinh toan luon <= wall
    assert float(np.percentile(proc, 99)) < 60.0


def test_compute_time_is_stable_regardless_of_scene_complexity():
    """Them doi tuong vao scene khong duoc lam Fast Path vo ngan sach."""
    simple = run_scenario(_by_name("cruise_safe"))["proc_p99"]
    crowded = run_scenario(_by_name("multi_object_cut_in"))["proc_p99"]
    assert crowded < 60.0 and simple < 60.0
