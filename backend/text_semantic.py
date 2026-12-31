"""Meaning-based scam check: multilingual-e5-small (INT8, CPU only, 0 MB VRAM) plus word features and a logistic head.

Catches scams the keyword rules miss because they are worded differently. Alone it only raises "suspicious".
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from backend.text_normalizer import normalize_scam_text

WORD_BUCKETS = 8192


class TextSemanticEngine:
    def __init__(self, model_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_dir / "model_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        head_path = model_dir / "head.json"
        if head_path.exists():  # absent only while the head is being trained
            head = json.loads(head_path.read_text(encoding="utf-8"))
            self.weights = np.asarray(head["weights"], dtype=np.float32)
            self.mean = np.asarray(head["mean"], dtype=np.float32)
            self.bias = float(head["bias"])
            self.threshold = float(head["threshold"])

    def embed(self, text: str) -> np.ndarray:
        ids = np.asarray([self.tokenizer.encode("query: " + text).ids], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        hidden = self.session.run(None, {k: v for k, v in feeds.items() if k in self.input_names})[0]
        vector = hidden[0].mean(axis=0)
        return vector / np.linalg.norm(vector)

    @staticmethod
    def word_features(text: str) -> np.ndarray:
        """Hashed single characters and character pairs, so obvious wording still counts next to the meaning."""
        vector = np.zeros(WORD_BUCKETS, dtype=np.float32)
        for size in (1, 2):
            for i in range(len(text) - size + 1):
                vector[zlib.crc32(text[i : i + size].encode()) % WORD_BUCKETS] = 1.0
        return vector / max(float(np.linalg.norm(vector)), 1.0)

    @staticmethod
    def combine(embedding: np.ndarray, words: np.ndarray, mean: np.ndarray) -> np.ndarray:
        centered = embedding - mean
        return np.concatenate([centered / np.linalg.norm(centered), words])

    def scam_probability(self, text: str) -> float:
        clean = normalize_scam_text(text)
        if not clean:
            return 0.0
        features = self.combine(self.embed(clean), self.word_features(clean), self.mean)
        return float(1.0 / (1.0 + np.exp(-(features @ self.weights + self.bias))))

    def is_suspicious(self, text: str) -> bool:
        return self.scam_probability(text) >= self.threshold
