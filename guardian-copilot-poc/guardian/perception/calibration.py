"""Confidence Calibration (Muc 6.3 — Uncertainty Estimation).

Van de: confidence tho cua detector KHONG phai xac suat that; model thuong
over-confident (noi 0.91 nhung thuc te dung ~0.73). Safety Kernel dung nguong
xac suat (R5) nen phai hieu chinh truoc khi dung.

Cach lam: temperature scaling — chia logit cho T > 1 de lam mem phan phoi,
T fit tren held-out set bang cach toi thieu NLL. Do chat luong bang
Expected Calibration Error (ECE).
"""
import numpy as np

from guardian.config.loader import CFG

EPS = 1e-6


def _logit(p: float | np.ndarray):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def calibrate_confidence(p: float, model: str = "object_detector",
                         temperature: float | None = None) -> float:
    """Confidence tho -> confidence da hieu chinh, theo T RIENG cua tung model.

    T > 1: model over-confident -> lam mem.  T < 1: under-confident -> lam sac.
    T = 1: chua fit -> giu nguyen (trung thuc hon la muon T cua model khac).
    """
    cfg = CFG.perception.calibration
    if not cfg["enabled"]:
        return float(p)
    T = temperature if temperature is not None else cfg[model]["temperature"]
    if abs(T - 1.0) < 1e-9:
        return float(p)
    return float(_sigmoid(_logit(p) / T))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """ECE: |accuracy - confidence| trung binh co trong so tren cac bin."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    conf = np.maximum(probs, 1 - probs)          # confidence cua class du doan
    pred = (probs >= 0.5).astype(int)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(probs)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(probs: np.ndarray, labels: np.ndarray,
                    grid: np.ndarray | None = None) -> dict:
    """Fit T tren held-out set bang grid search toi thieu NLL. Tra ve T + ECE truoc/sau."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    z = _logit(probs)
    grid = grid if grid is not None else np.linspace(0.1, 5.0, 491)

    def nll(T):
        p = np.clip(_sigmoid(z / T), EPS, 1 - EPS)
        return float(-(labels * np.log(p) + (1 - labels) * np.log(1 - p)).mean())

    losses = [nll(T) for T in grid]
    T_best = float(grid[int(np.argmin(losses))])
    p_cal = _sigmoid(z / T_best)
    return {
        "temperature": round(T_best, 3),
        "nll_before": round(nll(1.0), 4),
        "nll_after": round(nll(T_best), 4),
        "ece_before": round(expected_calibration_error(probs, labels), 4),
        "ece_after": round(expected_calibration_error(p_cal, labels), 4),
    }
