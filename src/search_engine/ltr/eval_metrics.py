import numpy as np
import torch
import math


def compute_metrics(
    true_rankings: list[float], pred_rankings: list[float], k: int
) -> dict[str, float]:
    labels = [tr if idx < k else 0 for idx, tr in enumerate(true_rankings)]
    return {
        f"mrr@{k}": mrr_at_k(labels, true_rankings),
        f"dcg@{k}": dcg_at_k(labels, true_rankings),
        f"ndcg@{k}": ndcg_at_k(labels, true_rankings),
    }


def mrr_at_k(scores, n, k: int):
    num_queries = scores.size(0)
    rr_list = []

    ranks = torch.argsort(scores, dim=1, descending=True) + 1

    for q in range(num_queries):
        topk = ranks[q, :k]
        reciprocal_ranks = torch.tensor(
            [1.0 / (i + 1) for i, r in enumerate(topk) if r <= n]
        )
        rr = reciprocal_ranks.max().item() if len(reciprocal_ranks) > 0 else 0.0
        rr_list.append(rr)


def dcg_at_k(scores, n, k):
    num_queries = scores.size(0)
    dcg_list = []

    ranks = torch.argsort(scores, dim=1, descending=True) + 1

    for q in range(num_queries):
        topk = ranks[q, :k]

        dcg = 0.0
        for i, r in enumerate(topk):
            if r <= n:
                dcg += 1.0 / math.log2(i + 2)

        dcg_list.append(dcg)

    return sum(dcg_list) / num_queries


def ndcg_at_k(labels: list[float], pred_rankings: list[float]) -> float:
    return dcg_at_k(labels, pred_rankings) / dcg_at_k(labels, labels)
