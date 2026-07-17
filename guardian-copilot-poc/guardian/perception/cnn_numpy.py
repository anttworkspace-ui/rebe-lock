"""Tiny 1D-CNN cho drowsiness classification, implement + train thuan numpy.

Kien truc: Conv1D(1->8, k=5) -> ReLU -> GlobalAvgPool -> Dense(8->2) -> Softmax
Input : cua so 30 frame EAR (shape [B, 1, 30])
Output: p(alert), p(drowsy)

Ly do implement tay thay vi PyTorch: chung minh hieu forward/backward cua CNN
o muc toan tu, va de export sang ONNX graph 1-1 khong phu thuoc framework.
"""
import numpy as np


def _im2col_1d(x, k):
    # x: [B, C, L] -> cols: [B, C*k, L-k+1]
    B, C, L = x.shape
    out_len = L - k + 1
    cols = np.zeros((B, C * k, out_len), dtype=x.dtype)
    for i in range(out_len):
        cols[:, :, i] = x[:, :, i:i + k].reshape(B, -1)
    return cols


class DrowsinessCNN:
    def __init__(self, in_ch=1, n_filters=8, kernel=5, n_classes=2, seed=42):
        rng = np.random.default_rng(seed)
        self.k = kernel
        self.W1 = rng.normal(0, 0.3, (n_filters, in_ch * kernel)).astype(np.float32)
        self.b1 = np.zeros(n_filters, dtype=np.float32)
        self.W2 = rng.normal(0, 0.3, (n_filters, n_classes)).astype(np.float32)
        self.b2 = np.zeros(n_classes, dtype=np.float32)

    # ---------- forward ----------
    def forward(self, x, cache=False):
        cols = _im2col_1d(x, self.k)                      # [B, C*k, L']
        conv = np.einsum("fc,bcl->bfl", self.W1, cols) + self.b1[None, :, None]
        relu = np.maximum(conv, 0)
        pooled = relu.mean(axis=2)                        # GlobalAvgPool -> [B, F]
        logits = pooled @ self.W2 + self.b2               # [B, 2]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        if cache:
            self._c = (x, cols, conv, relu, pooled, probs)
        return probs

    # ---------- backward + SGD ----------
    def train_step(self, x, y, lr=0.05):
        B = x.shape[0]
        probs = self.forward(x, cache=True)
        _, cols, conv, relu, pooled, _ = self._c

        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1
        dlogits /= B

        dW2 = pooled.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dpooled = dlogits @ self.W2.T                      # [B, F]

        Lp = relu.shape[2]
        drelu = np.repeat(dpooled[:, :, None], Lp, axis=2) / Lp
        dconv = drelu * (conv > 0)

        dW1 = np.einsum("bfl,bcl->fc", dconv, cols)
        db1 = dconv.sum(axis=(0, 2))

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

        loss = -np.log(probs[np.arange(B), y] + 1e-9).mean()
        return float(loss)


def make_synthetic_ear_dataset(n=2000, window=30, seed=7, hard_fraction=0.4):
    """Sinh chuoi EAR tong hop, CO vung bien mo ho (nhu du lieu that).

    - Mau "de" (60%): alert ro rang (EAR ~0.30, chop mat ngan) hoac drowsy ro rang
      (EAR tut + microsleep 8-14 frame).
    - Mau "kho" (40%): mot continuum severity s ~ U(0,1). Do dai nham mat va muc tut
      EAR ti le voi s; nhan that duoc rut tu Bernoulli(sigmoid(8*(s-0.5))).
      Nghia la quanh s=0.5 nhan THUC SU khong xac dinh — day chinh la vung ma
      confidence cua model phai phan anh dung xac suat, va la ly do can calibration
      truoc khi dua vao Safety Kernel (Rule R5).
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 1, window), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if rng.random() < hard_fraction:
            s = rng.uniform(0.0, 1.0)
            base = 0.30 + rng.normal(0, 0.012, window) - 0.06 * s
            length = int(2 + 12 * s)
            start = rng.integers(0, max(1, window - length))
            base[start:start + length] = rng.uniform(0.06, 0.20) + 0.05 * (1 - s)
            p_drowsy = 1.0 / (1.0 + np.exp(-8.0 * (s - 0.5)))
            label = int(rng.random() < p_drowsy)
        else:
            label = int(rng.random() < 0.5)
            base = 0.30 + rng.normal(0, 0.01, window)
            if label:
                base -= rng.uniform(0.03, 0.08)
                start = rng.integers(0, window - 14)
                base[start:start + rng.integers(8, 14)] = rng.uniform(0.05, 0.15)
            elif rng.random() < 0.7:
                start = rng.integers(0, window - 4)
                base[start:start + rng.integers(2, 4)] = rng.uniform(0.08, 0.18)
        X[i, 0] = np.clip(base + rng.normal(0, 0.008, window), 0.02, 0.45)
        y[i] = label
    return X, y
