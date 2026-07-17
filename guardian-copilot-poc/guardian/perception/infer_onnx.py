"""Edge inference: load ONNX bang onnxruntime + benchmark latency (Fast Path budget: Inference 35ms)."""
import time

import numpy as np
import onnxruntime as ort


class OnnxDrowsinessDetector:
    def __init__(self, model_path="models/drowsiness_cnn.onnx"):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.warmup()

    def warmup(self, n: int = 10):
        """Chay truoc vai lan luc khoi dong: cold start cua ORT ton hang chuc ms,
        khong duoc de frame dau tien sau khi no may phai tra gia do."""
        x = np.zeros((1, 1, 30), dtype=np.float32)
        for _ in range(n):
            self.sess.run(None, {"ear_window": x})

    def predict(self, ear_window: np.ndarray) -> dict:
        """ear_window: [30] float -> {p_drowsy, latency_ms}"""
        x = ear_window.astype(np.float32).reshape(1, 1, -1)
        t0 = time.perf_counter()
        probs = self.sess.run(None, {"ear_window": x})[0][0]
        dt = (time.perf_counter() - t0) * 1000
        return {"p_alert": float(probs[0]), "p_drowsy": float(probs[1]), "latency_ms": dt}

    def benchmark(self, n=500) -> dict:
        x = np.random.rand(1, 1, 30).astype(np.float32) * 0.3
        # warmup
        for _ in range(20):
            self.sess.run(None, {"ear_window": x})
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.sess.run(None, {"ear_window": x})
            lat.append((time.perf_counter() - t0) * 1000)
        lat = np.array(lat)
        return {
            "p50_ms": float(np.percentile(lat, 50)),
            "p99_ms": float(np.percentile(lat, 99)),
            "max_ms": float(lat.max()),
            "runs": n,
        }


if __name__ == "__main__":
    det = OnnxDrowsinessDetector()
    print("Benchmark ONNX inference:", det.benchmark())
