import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

LABEL_GAINS: dict[str, float] = {
    "weak_positive": 1.0,
    "medium_positive": 2.0,
    "strong_positive": 3.0,
}


@dataclass(frozen=True)
class EvalSummary:
    """Offline retrieval and ranking metrics for a matching benchmark split."""

    split_name: str
    num_candidates: int
    num_pairs: int
    ndcg_at_5: float
    mrr: float
    spearman: float


def _dcg(gains: Sequence[float]) -> float:
    return float(
        sum((math.pow(2.0, gain) - 1.0) / math.log2(idx + 2) for idx, gain in enumerate(gains))
    )


def ndcg_at_k(relevances: Sequence[float], scores: Sequence[float], k: int = 5) -> float:
    """Compute Normalized Discounted Cumulative Gain at cutoff k."""
    if not relevances or k <= 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], -relevances[i]))[:k]
    dcg = _dcg([relevances[i] for i in order])
    ideal = _dcg(sorted(relevances, reverse=True)[:k])
    return dcg / ideal if ideal > 0.0 else 0.0


def mean_reciprocal_rank(relevant_flags: Sequence[bool], scores: Sequence[float]) -> float:
    """Compute Reciprocal Rank for the highest-ranked relevant item."""
    if not relevant_flags:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], not relevant_flags[i]))
    for rank, idx in enumerate(order, start=1):
        if relevant_flags[idx]:
            return 1.0 / rank
    return 0.0


def _average_ranks(values: Sequence[float]) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for pos in range(i, j):
            ranks[order[pos]] = avg_rank
        i = j
    return ranks


def spearman_correlation(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient."""
    if len(y_true) < 2 or len(y_true) != len(y_pred):
        return 0.0
    rx = _average_ranks(y_true)
    ry = _average_ranks(y_pred)
    rx_centered = rx - rx.mean()
    ry_centered = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_centered**2) * np.sum(ry_centered**2)))
    return float(np.sum(rx_centered * ry_centered) / denom) if denom > 0.0 else 0.0


def evaluate_ranking_predictions(
    pairs_df: pl.DataFrame,
    split_name: str,
    score_col: str = "pred_score",
) -> EvalSummary:
    """Compute mean NDCG@5, MRR, and Spearman across grouped candidates."""
    if pairs_df.is_empty():
        return EvalSummary(split_name, 0, 0, 0.0, 0.0, 0.0)
    ndcg_scores: list[float] = []
    mrr_scores: list[float] = []
    all_true: list[float] = []
    all_pred: list[float] = []
    for _, group in pairs_df.group_by("candidate_id", maintain_order=True):
        labels = [str(v) for v in group["label_strength"].to_list()]
        gains = [LABEL_GAINS.get(lbl, 0.0) for lbl in labels]
        preds = [float(v) for v in group[score_col].to_list()]
        trues = [float(v) for v in group["final_score"].to_list()]
        has_strong = any(lbl == "strong_positive" for lbl in labels)
        rel_flags = [
            lbl == "strong_positive" if has_strong else lbl == "medium_positive" for lbl in labels
        ]
        ndcg_scores.append(ndcg_at_k(gains, preds, k=5))
        mrr_scores.append(mean_reciprocal_rank(rel_flags, preds))
        all_true.extend(trues)
        all_pred.extend(preds)
    return EvalSummary(
        split_name=split_name,
        num_candidates=len(ndcg_scores),
        num_pairs=pairs_df.height,
        ndcg_at_5=float(np.mean(ndcg_scores)),
        mrr=float(np.mean(mrr_scores)),
        spearman=spearman_correlation(all_true, all_pred),
    )
