"""Perception Engine: gom PERCLOS + CNN-ONNX + detection thanh 1 frame cho pipeline.

Tren xe that: camera/IR -> NVIDIA backbone (shared) -> 4 head (Driver Monitor,
Object Detection, Lane, Road Surface) -> Scene Graph + Risk Embedding.
O PoC nay: Driver Monitor la that (PERCLOS + CNN-ONNX chay onnxruntime);
Object Detection duoc thay bang ground truth cua kich ban replay
(se noi vao replay video Starter Pack V3 o Vong 2 — chi doi nguon detections).
"""
from collections import deque
from pathlib import Path

import numpy as np

from guardian.config.loader import CFG
from guardian.perception.infer_onnx import OnnxDrowsinessDetector
from guardian.perception.perclos import PerclosWindow

MODEL_PATH = Path(__file__).resolve().parents[2] / CFG.model_registry["perception"]["path"]


class PerceptionEngine:
    def __init__(self, model_path: str | Path = MODEL_PATH):
        self.detector = OnnxDrowsinessDetector(str(model_path))
        self.perclos = PerclosWindow()
        self.window = CFG.perception.perclos_window
        self.buffer = deque(maxlen=self.window)

    def process(self, raw: dict) -> dict:
        """raw: {ear, detections, ego_speed, road, camera_ok, human_override}"""
        ear = raw["ear"]
        self.buffer.append(ear)
        rep = self.perclos.update(ear)
        if len(self.buffer) == self.window and raw.get("camera_ok", True):
            out = self.detector.predict(np.array(self.buffer))
            rep["p_drowsy"] = out["p_drowsy"]
        else:
            rep["p_drowsy"] = 0.0
        return {
            "driver": rep,
            "detections": raw.get("detections", []),
            "ego_speed": raw["ego_speed"],
            "road": raw.get("road", "dry"),
            "camera_ok": raw.get("camera_ok", True),
            "human_override": raw.get("human_override", False),
        }
