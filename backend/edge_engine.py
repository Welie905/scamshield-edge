"""Lightweight ONNX Runtime Edge AI engine with Windows DirectML GPU acceleration."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from PIL import Image


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "edge_vision_proto.onnx"


def ensure_prototype_onnx_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Build a compact 224x224 CNN ONNX model locally for W1 GPU pipeline verification."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists():
        return model_path

    rng = np.random.default_rng(42)

    # Layer 1: Conv 3 -> 32 (3x3, stride 2, pad 1) -> 112x112
    w1 = rng.standard_normal((32, 3, 3, 3), dtype=np.float32) * 0.1
    b1 = np.zeros((32,), dtype=np.float32)

    # Layer 2: Conv 32 -> 64 (3x3, stride 2, pad 1) -> 56x56
    w2 = rng.standard_normal((64, 32, 3, 3), dtype=np.float32) * 0.05
    b2 = np.zeros((64,), dtype=np.float32)

    # Layer 3: Conv 64 -> 128 (3x3, stride 2, pad 1) -> 28x28
    w3 = rng.standard_normal((128, 64, 3, 3), dtype=np.float32) * 0.05
    b3 = np.zeros((128,), dtype=np.float32)

    # Classifier: GlobalAveragePool -> Flatten -> Gemm (128 -> 2: [authentic, suspicious])
    w_fc = rng.standard_normal((2, 128), dtype=np.float32) * 0.05
    b_fc = np.zeros((2,), dtype=np.float32)

    initializers = [
        numpy_helper.from_array(w1, "w1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(w2, "w2"),
        numpy_helper.from_array(b2, "b2"),
        numpy_helper.from_array(w3, "w3"),
        numpy_helper.from_array(b3, "b3"),
        numpy_helper.from_array(w_fc, "w_fc"),
        numpy_helper.from_array(b_fc, "b_fc"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("Conv", ["r2", "w3", "b3"], ["c3"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c3"], ["r3"]),
        helper.make_node("GlobalAveragePool", ["r3"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "w_fc", "b_fc"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["probs"], axis=1),
    ]

    graph = helper.make_graph(
        nodes,
        "ScamShieldEdgeVisionProto",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 2])],
        initializer=initializers,
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(model_path))
    return model_path


class EdgeVisionEngine:
    """Runs lightweight 224x224 ONNX vision models on DirectML GPU (RTX 3050) or CPU."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, prefer_gpu: bool = True):
        self.model_path = ensure_prototype_onnx_model(model_path)
        available = ort.get_available_providers()
        if prefer_gpu and "DmlExecutionProvider" in available:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=sess_options, providers=providers)
        self.active_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name

        # Warm up 1 inference pass so first real request has low latency
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    @staticmethod
    def preprocess_image(image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB").resize((224, 224))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(arr)

    def predict_tensor(self, tensor: np.ndarray) -> dict:
        t0 = time.perf_counter()
        probs = self.session.run(None, {self.input_name: tensor})[0][0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "authentic_prob": round(float(probs[0]), 4),
            "suspicious_prob": round(float(probs[1]), 4),
            "latency_ms": round(elapsed_ms, 2),
            "provider": self.active_providers[0],
        }

    def predict_image(self, image: Image.Image) -> dict:
        tensor = self.preprocess_image(image)
        return self.predict_tensor(tensor)
