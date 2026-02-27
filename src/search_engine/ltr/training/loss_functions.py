import torch
import torch.nn.functional as F


def listwise_loss(scores, labels):
    labels_prob = F.softmax(-labels, dim=1)
    pred_prob = F.log_softmax(scores, dim=1)
    return -(labels_prob * pred_prob).sum(dim=1).mean()


def pairwise_margin_loss(scores, batch_labels, margin=1.0):
    scores = scores.view(-1)
    batch_labels = batch_labels.view(-1)
    pos_idx, neg_idx = torch.where(batch_labels[:, None] < batch_labels[None, :])

    if len(pos_idx) > 0:
        pos_scores = scores[pos_idx]
        neg_scores = scores[neg_idx]
        target = torch.ones_like(pos_scores)
        loss = F.margin_ranking_loss(pos_scores, neg_scores, target, margin=margin)
    else:
        loss = torch.tensor(0.0, device=scores.device)

    return loss
