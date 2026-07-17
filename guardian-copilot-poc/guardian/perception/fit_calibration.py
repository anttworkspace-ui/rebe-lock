"""Fit temperature scaling tren held-out set + bao cao ECE truoc/sau.

    python -m guardian.perception.fit_calibration

Ly do ton tai: confidence tho cua model KHONG phai xac suat that. Safety Kernel R5
dung nguong xac suat, nen neu model over-confident thi kernel se cho phanh gap dua
tren mot du doan thuc chat chi dung ~70%. Fit T tren held-out roi ghi vao
guardian.yaml -> ca he thong dung confidence da hieu chinh.
"""
import numpy as np

from guardian.perception.calibration import expected_calibration_error, fit_temperature
from guardian.perception.cnn_numpy import DrowsinessCNN, make_synthetic_ear_dataset
from guardian.perception.train_export import WINDOW, train


def main():
    model, (X_val, y_val), acc = train(epochs=30)
    # held-out rieng biet (seed khac) de fit T, tranh fit tren chinh tap danh gia
    X_cal, y_cal = make_synthetic_ear_dataset(n=800, window=WINDOW, seed=99)
    X_test, y_test = make_synthetic_ear_dataset(n=800, window=WINDOW, seed=123)

    p_cal = model.forward(X_cal)[:, 1]
    p_test = model.forward(X_test)[:, 1]

    res = fit_temperature(p_cal, y_cal)
    print("\n── Temperature scaling (fit trên held-out calibration set, n=800) ──")
    for k, v in res.items():
        print(f"  {k:<14}: {v}")

    T = res["temperature"]
    z = np.log(np.clip(p_test, 1e-6, 1 - 1e-6) / (1 - np.clip(p_test, 1e-6, 1 - 1e-6)))
    p_test_cal = 1 / (1 + np.exp(-z / T))
    ece_before = expected_calibration_error(p_test, y_test)
    ece_after = expected_calibration_error(p_test_cal, y_test)

    print("\n── Kiểm chứng trên test set độc lập (n=800) ──")
    print(f"  accuracy            : {acc:.3f}")
    print(f"  ECE trước hiệu chỉnh: {ece_before:.4f}")
    print(f"  ECE sau hiệu chỉnh  : {ece_after:.4f}")
    print(f"  mean confidence trước: {np.maximum(p_test, 1-p_test).mean():.3f}")
    print(f"  mean confidence sau  : {np.maximum(p_test_cal, 1-p_test_cal).mean():.3f}")
    print(f"\n  => đặt perception.calibration.driver_monitor.temperature = {T} trong guardian.yaml")


if __name__ == "__main__":
    main()
