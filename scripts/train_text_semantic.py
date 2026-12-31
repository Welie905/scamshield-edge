"""Train the head used by backend/text_semantic.py from data/text_train (hand-written messages).

The threshold comes from 5-fold cross-validation; benchmarks/text_exam is never read here.
The UCI SMS Spam Collection (English, 2011) was tried as extra data and did not help, so it is not used.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.text_normalizer import normalize_scam_text  # noqa: E402
from backend.text_semantic import TextSemanticEngine  # noqa: E402

MAX_FALSE_ALARM = 0.02


def fit(x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, l2: float) -> np.ndarray:
    x1 = np.hstack([x, np.ones((len(x), 1))])
    sign = 2 * y - 1

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        margin = sign * (x1 @ w)
        value = np.sum(sample_weight * np.logaddexp(0, -margin)) + 0.5 * l2 * np.sum(w[:-1] ** 2)
        grad = -x1.T @ (sample_weight * sign / (1 + np.exp(np.clip(margin, -500, 500))))
        grad[:-1] += l2 * w[:-1]
        return value, grad

    return minimize(loss, np.zeros(x1.shape[1]), jac=True, method="L-BFGS-B").x


def predict(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(x @ w[:-1] + w[-1])))


def balanced(y: np.ndarray, total: float) -> np.ndarray:
    return np.where(y == 1, total / 2 / max(y.sum(), 1), total / 2 / max((1 - y).sum(), 1))


def main() -> None:
    engine = TextSemanticEngine(ROOT / "models" / "text_semantic")
    folder = ROOT / "data" / "text_train"

    def read(kind: str) -> list[str]:
        return [t for f in sorted(folder.glob(f"zh_{kind}*.txt")) for t in f.read_text(encoding="utf-8").splitlines()]

    scam, legit = read("scam"), read("legit")
    texts = [normalize_scam_text(t) for t in scam + legit]
    y = np.array([1] * len(scam) + [0] * len(legit))
    embeddings = np.stack([engine.embed(t) for t in texts])
    mean = embeddings.mean(axis=0)
    x = np.stack([engine.combine(e, engine.word_features(t), mean) for e, t in zip(embeddings, texts)])

    folds = np.random.default_rng(7).permutation(len(y)) % 5
    best = None
    for l2 in (0.1, 0.3, 1.0):
        oof = np.zeros(len(y))
        for k in range(5):
            tr = folds != k
            oof[~tr] = predict(x[~tr], fit(x[tr], y[tr], balanced(y[tr], tr.sum()), l2))
        threshold = float(np.quantile(oof[y == 0], 1 - MAX_FALSE_ALARM)) + 1e-6
        caught = float((oof[y == 1] >= threshold).mean())
        print(f"l2={l2} threshold={threshold:.3f} caught={caught:.1%} false={(oof[y == 0] >= threshold).mean():.1%}")
        if best is None or caught > best[0]:
            best = (caught, l2, threshold)

    _, l2, threshold = best
    w = fit(x, y, balanced(y, len(y)), l2)
    head = {
        "mean": [round(float(v), 6) for v in mean],
        "weights": [round(float(v), 4) for v in w[:-1]],
        "bias": round(float(w[-1]), 5),
        "threshold": round(threshold, 4),
    }
    (ROOT / "models" / "text_semantic" / "head.json").write_text(json.dumps(head), encoding="utf-8")
    print(f"chosen l2={l2} threshold={threshold:.3f} from {len(scam)} scam / {len(legit)} normal messages")


if __name__ == "__main__":
    main()
