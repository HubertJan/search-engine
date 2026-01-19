
import numpy as np

def mrr(true_rankings: list[float], pred_rankings: list[float]) -> float:
    return max(min(1, tr) / pr for tr, pr in zip(true_rankings, pred_rankings) if tr > 0)

def recall_at_k(relevance_scores: list[float], k: int) -> float:
    rs = np.array(relevance_scores)[:k]
    return int(np.any(rs > 0))

def dcg(true_rankings: list[float], pred_rankings: list[float]) -> float:
    relevance_scores = np.array(pred_rankings)
    if relevance_scores.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevance_scores.size + 2))
    return np.sum(relevance_scores / discounts)

def ndcg(true_rankings: list[float], pred_rankings: list[float]) -> float:
    actual_dcg = dcg(true_rankings, pred_rankings)
    ideal_dcg = dcg(sorted(true_rankings, pred_rankings, reverse=True))
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0
