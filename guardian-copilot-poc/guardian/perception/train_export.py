"""Train DrowsinessCNN (numpy) -> export ONNX graph -> verify parity voi onnxruntime.

Chay:  python -m guardian.perception.train_export
Output: models/drowsiness_cnn.onnx  (+ bao cao accuracy & parity)
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .cnn_numpy import DrowsinessCNN, make_synthetic_ear_dataset

WINDOW = 30
MODEL_PATH = "models/drowsiness_cnn.onnx"


def train(epochs=30, batch=64):
    X, y = make_synthetic_ear_dataset(n=2400, window=WINDOW)
    n_train = 2000
    Xtr, ytr, Xte, yte = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    model = DrowsinessCNN()
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        idx = rng.permutation(n_train)
        losses = []
        for s in range(0, n_train, batch):
            b = idx[s:s + batch]
            losses.append(model.train_step(Xtr[b], ytr[b]))
        if (ep + 1) % 10 == 0:
            acc = (model.forward(Xte).argmax(1) == yte).mean()
            print(f"epoch {ep+1:2d}  loss={np.mean(losses):.4f}  val_acc={acc:.3f}")
    test_acc = float((model.forward(Xte).argmax(1) == yte).mean())
    return model, (Xte, yte), test_acc


def export_onnx(model: DrowsinessCNN, path=MODEL_PATH):
    """Dung ONNX graph tuong ung 1-1 voi forward pass numpy."""
    F, Ck = model.W1.shape
    k = model.k
    W_conv = model.W1.reshape(F, 1, k)  # [F, C_in, k]

    inits = [
        numpy_helper.from_array(W_conv, "W1"),
        numpy_helper.from_array(model.b1, "b1"),
        numpy_helper.from_array(model.W2.astype(np.float32), "W2"),
        numpy_helper.from_array(model.b2.astype(np.float32), "b2"),
    ]
    nodes = [
        helper.make_node("Conv", ["ear_window", "W1", "b1"], ["conv"], kernel_shape=[k]),
        helper.make_node("Relu", ["conv"], ["relu"]),
        helper.make_node("ReduceMean", ["relu"], ["pooled"], axes=[2], keepdims=0),
        helper.make_node("Gemm", ["pooled", "W2", "b2"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probs"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "guardian_drowsiness_cnn",
        inputs=[helper.make_tensor_value_info("ear_window", TensorProto.FLOAT, ["batch", 1, WINDOW])],
        outputs=[helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["batch", 2])],
        initializer=inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                          producer_name="guardian-copilot-poc")
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def verify_parity(model, Xte, path=MODEL_PATH):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ref = model.forward(Xte)
    out = sess.run(None, {"ear_window": Xte})[0]
    max_diff = float(np.abs(ref - out).max())
    return max_diff


if __name__ == "__main__":
    model, (Xte, yte), acc = train()
    path = export_onnx(model)
    diff = verify_parity(model, Xte, path)
    print(f"\n[OK] test accuracy       : {acc:.3f}")
    print(f"[OK] exported            : {path}")
    print(f"[OK] numpy vs ONNX parity: max|diff| = {diff:.2e}")
    assert diff < 1e-4, "ONNX graph khong khop forward numpy!"
