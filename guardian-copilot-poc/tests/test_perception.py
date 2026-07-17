from pathlib import Path

import numpy as np
import pytest

from guardian.perception.calibration import (calibrate_confidence,
                                             expected_calibration_error, fit_temperature)
from guardian.perception.cnn_numpy import DrowsinessCNN, make_synthetic_ear_dataset
from guardian.perception.perclos import PerclosWindow

MODEL = Path(__file__).resolve().parents[1] / "models/drowsiness_cnn.onnx"


def test_perclos_distinguishes_blink_from_microsleep():
    pw = PerclosWindow()
    for _ in range(10):
        pw.update(0.30)
    r = pw.update(0.10)
    assert r["is_blink"] and not r["is_microsleep"]
    for _ in range(9):
        r = pw.update(0.10)
    assert r["is_microsleep"] and r["driver_state"] == "FATIGUE_CRITICAL"


def test_perclos_alert_driver_stays_alert():
    pw = PerclosWindow()
    for _ in range(30):
        assert pw.update(0.30)["driver_state"] == "ALERT"


def test_cnn_learns_the_task():
    X, y = make_synthetic_ear_dataset(n=1200, seed=11)
    m = DrowsinessCNN()
    rng = np.random.default_rng(0)
    for _ in range(25):
        idx = rng.permutation(1000)
        for s in range(0, 1000, 64):
            m.train_step(X[idx[s:s + 64]], y[idx[s:s + 64]])
    acc = (m.forward(X[1000:]).argmax(1) == y[1000:]).mean()
    assert acc > 0.80


def test_dataset_has_genuinely_ambiguous_region():
    """Bai toan phai co vung mo ho, neu khong thi calibration vo nghia."""
    X, y = make_synthetic_ear_dataset(n=4000, seed=5)
    assert 0.4 < y.mean() < 0.6                      # can bang nhan
    m = DrowsinessCNN()
    rng = np.random.default_rng(1)
    for _ in range(25):
        idx = rng.permutation(3000)
        for s in range(0, 3000, 64):
            m.train_step(X[idx[s:s + 64]], y[idx[s:s + 64]])
    acc = (m.forward(X[3000:]).argmax(1) == y[3000:]).mean()
    assert acc < 0.99                                # khong tach tuyen tinh hoan hao


def test_temperature_scaling_reduces_ece():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    # mo phong model UNDER-confident: keo confidence ve gan 0.5
    p_true = np.where(labels == 1, rng.beta(8, 2, 2000), rng.beta(2, 8, 2000))
    p_soft = 0.5 + (p_true - 0.5) * 0.35
    res = fit_temperature(p_soft, labels)
    assert res["ece_after"] < res["ece_before"]
    assert res["nll_after"] <= res["nll_before"]


def test_calibration_is_per_model_and_identity_when_unfitted():
    # object_detector chua fit (T=1.0) -> giu nguyen, khong muon T cua model khac
    assert calibrate_confidence(0.52, model="object_detector") == pytest.approx(0.52)
    # driver_monitor da fit (T=0.17) -> co thay doi
    assert calibrate_confidence(0.60, model="driver_monitor") != pytest.approx(0.60)


def test_calibration_preserves_ordering_and_bounds():
    ps = [0.05, 0.3, 0.5, 0.7, 0.99]
    cal = [calibrate_confidence(p, model="driver_monitor") for p in ps]
    assert all(0.0 <= c <= 1.0 for c in cal)
    assert cal == sorted(cal)                        # don dieu: khong dao thu tu
    assert calibrate_confidence(0.5, model="driver_monitor") == pytest.approx(0.5, abs=1e-6)


@pytest.mark.skipif(not MODEL.exists(), reason="chay train_export truoc")
def test_onnx_model_detects_clear_drowsy_window():
    from guardian.perception.infer_onnx import OnnxDrowsinessDetector
    det = OnnxDrowsinessDetector(str(MODEL))
    alert = np.full(30, 0.30) + np.random.default_rng(1).normal(0, 0.01, 30)
    drowsy = alert.copy()
    drowsy[8:24] = 0.07
    assert det.predict(alert)["p_drowsy"] < 0.5
    assert det.predict(drowsy)["p_drowsy"] > 0.5


@pytest.mark.skipif(not MODEL.exists(), reason="chay train_export truoc")
def test_onnx_matches_numpy_forward():
    import onnxruntime as ort
    from guardian.perception.train_export import export_onnx, train
    model, (Xte, _), _ = train(epochs=3)
    path = export_onnx(model, str(MODEL.parent / "_parity_check.onnx"))
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ref = model.forward(Xte)
    out = sess.run(None, {"ear_window": Xte})[0]
    assert np.abs(ref - out).max() < 1e-4
