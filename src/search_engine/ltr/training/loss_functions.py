import torch
import torch.nn.functional as F


def listwise_loss(scores, labels):
    pred_log_prob = F.log_softmax(scores, dim=1)
    return -(labels * pred_log_prob).sum(dim=1).mean()


def pairwise_margin_loss(scores, batch_labels, margin=1.0):
    total_loss = torch.tensor(0.0, device=scores.device)
    num_queries = 0

    for i in range(scores.size(0)):
        s = scores[i]
        l = batch_labels[i]
        pos_idx, neg_idx = torch.where(l[:, None] > l[None, :])

        if len(pos_idx) > 0:
            pos_scores = s[pos_idx]
            neg_scores = s[neg_idx]
            target = torch.ones_like(pos_scores)
            total_loss += F.margin_ranking_loss(pos_scores, neg_scores, target, margin=margin)
            num_queries += 1

    return total_loss / max(num_queries, 1)
