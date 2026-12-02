"""Retrieval and verification metrics, plus calibration for a candidate shortlist.

The plan's point: **retrieval is not verification.** SPOT-Face reports R@1 88.4% on CUFS with
ROC-AUC 0.65 because it was tuned for ranking. Report both, and never turn a shortlist into an
identity decision.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def score_matrix(query_emb: np.ndarray, gallery_emb: np.ndarray) -> np.ndarray:
    q = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-8)
    g = gallery_emb / (np.linalg.norm(gallery_emb, axis=1, keepdims=True) + 1e-8)
    return q @ g.T


def cmc(scores: np.ndarray, query_ids: Sequence[str], gallery_ids: Sequence[str],
        ranks: Sequence[int] = (1, 5, 10, 20)) -> Dict[str, float]:
    gallery_ids = list(gallery_ids)
    order = np.argsort(-scores, axis=1)
    hits = {r: 0 for r in ranks}
    for i, qid in enumerate(query_ids):
        ranked = [gallery_ids[j] for j in order[i]]
        try:
            rank = ranked.index(qid) + 1
        except ValueError:
            continue
        for r in ranks:
            if rank <= r:
                hits[r] += 1
    n = max(1, len(query_ids))
    return {f"rank{r}": hits[r] / n for r in ranks}


def mean_average_precision(scores: np.ndarray, query_ids: Sequence[str],
                           gallery_ids: Sequence[str]) -> float:
    gallery_ids = list(gallery_ids)
    order = np.argsort(-scores, axis=1)
    aps = []
    for i, qid in enumerate(query_ids):
        ranked = [gallery_ids[j] for j in order[i]]
        rel = np.array([1 if g == qid else 0 for g in ranked])
        if rel.sum() == 0:
            continue
        precision = np.cumsum(rel) / (np.arange(len(rel)) + 1)
        aps.append(float((precision * rel).sum() / rel.sum()))
    return float(np.mean(aps)) if aps else float("nan")


def verification_pairs(scores: np.ndarray, query_ids: Sequence[str], gallery_ids: Sequence[str],
                       rng: np.random.Generator, n_neg: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    """Genuine scores (query vs its own gallery entry) and impostor scores (random pairs)."""
    gallery_ids = list(gallery_ids)
    idx = {g: i for i, g in enumerate(gallery_ids)}
    genuine = np.array([scores[i, idx[q]] for i, q in enumerate(query_ids) if q in idx])
    n = scores.shape[0]
    qi = rng.integers(0, n, n_neg)
    gi = rng.integers(0, scores.shape[1], n_neg)
    impostor = scores[qi, gi]
    mask = np.array([gallery_ids[g] != query_ids[q] for q, g in zip(qi, gi)])
    return genuine, impostor[mask]


def roc_auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    s = np.concatenate([genuine, impostor])
    return float(roc_auc_score(y, s))


def tar_at_far(genuine: np.ndarray, impostor: np.ndarray, far: float) -> float:
    """TAR at a fixed FAR (report 1e-2 and 1e-3 for forensic shortlists)."""
    if impostor.size == 0:
        return float("nan")
    thr = np.quantile(impostor, 1.0 - far)
    return float((genuine >= thr).mean())


def roc_curve(genuine: np.ndarray, impostor: np.ndarray, n: int = 200) -> List[dict]:
    y = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    s = np.concatenate([genuine, impostor])
    order = np.argsort(-s)
    y = y[order]
    s = s[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    grid = np.linspace(0, len(s) - 1, n).astype(int)
    return [
        {"threshold": float(s[i]), "far": float(fp[i] / max(1, (1 - y).sum())),
         "tar": float(tp[i] / max(1, y.sum()))}
        for i in grid
    ]


# ---------------------------------------------------------------------------
# calibration of the score -> probability mapping
# ---------------------------------------------------------------------------


def fit_platt(genuine: np.ndarray, impostor: np.ndarray) -> Dict[str, float]:
    """Logistic calibration on held-out scores: p(same|score) = sigmoid(a*score + b)."""
    from sklearn.linear_model import LogisticRegression

    y = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    x = np.concatenate([genuine, impostor]).reshape(-1, 1)
    clf = LogisticRegression().fit(x, y)
    return {"a": float(clf.coef_[0, 0]), "b": float(clf.intercept_[0])}


def apply_platt(scores: np.ndarray, calib: Dict[str, float]) -> np.ndarray:
    z = calib["a"] * np.asarray(scores) + calib["b"]
    return 1.0 / (1.0 + np.exp(-z))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Dict:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs > lo) & (probs <= hi)
        if not m.any():
            continue
        conf, acc = float(probs[m].mean()), float(labels[m].mean())
        ece += float(m.mean()) * abs(acc - conf)
        rows.append({"bin_lo": float(lo), "bin_hi": float(hi), "n": int(m.sum()),
                     "confidence": conf, "accuracy": acc})
    return {"ece": ece, "bins": rows}


def shortlist(scores: np.ndarray, gallery_ids: Sequence[str], k: int = 5,
              probs: np.ndarray | None = None, abstain_band: float = 0.05) -> List[dict]:
    """Ranked candidates with calibrated probability and an explicit `inconclusive` flag.

    A shortlist is the only honest output shape for this task: never a single "this is the
    suspect". The abstain band fires when the top candidates are indistinguishable.
    """
    order = np.argsort(-scores)[:k]
    top_p = float(probs[order[0]]) if probs is not None and len(order) else None
    rows = []
    for rank, j in enumerate(order, start=1):
        p = float(probs[j]) if probs is not None else None
        rows.append({
            "rank": rank,
            "candidate": gallery_ids[j],
            "score": float(scores[j]),
            "probability": p,
            # the shortlist abstains when even the best candidate is not better than a coin
            # flip -- a ranked list is not an identification either way
            "inconclusive": bool(top_p is not None and top_p < max(0.5, abstain_band)),
        })
    return rows
