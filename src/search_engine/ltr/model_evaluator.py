import torch
import math
from datasets import Dataset
import logging
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from search_engine.ltr.feature_extractor import FEATURE_NAMES

from search_engine.ltr import LTRModel

logger = logging.getLogger("ModelEvaluation")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

class ModelEvaluator():
    def __init__(self, ltr_model: LTRModel, test_split: Dataset):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ltr_model.to(self.device)
        self.test_split = test_split


    def evaluate(self, relevance_threshold: int = 10, k: int = 10):
        logger.info("Loading test split...")
        self.test_split.set_format(type="torch", columns=["features", "labels"])
        self.test_dataloader = DataLoader(self.test_split, shuffle=False)

        self.model.eval()
        ndcg_score = 0
        for batch in tqdm(self.test_dataloader):
            features = batch["features"].to(self.device)
            labels = batch["labels"].to(self.device)

            with torch.no_grad():
                scores = self.model(features)
                ranked_indices = torch.argsort(scores, descending=False) + 1

            ndcg_score += self._ndcg_at_k(ranked_indices, labels, k)
        
        print(ndcg_score / len(self.test_dataloader))


    def _dcg_at_k(self, prediction: torch.Tensor, label: torch.Tensor, k: int):
        prediction = prediction.view(-1)
        label = label.view(-1)

        N = label.size(0)
        k = min(k, N)

        relevance = torch.empty(N + 1, device=self.device, dtype=torch.float)
        relevance[label.long()] = torch.arange(N, 0, -1, device=self.device).float()
        rel_pred = relevance[prediction.long()][:k].float()

        positions = torch.arange(1, k + 1, device=self.device).float()
        discounts = torch.log2(positions + 1)

        dcg = ((2 ** rel_pred - 1) / discounts).sum()
        return dcg


    def _ndcg_at_k(self, prediction: torch.Tensor, label: torch.Tensor, k: int):
        prediction = prediction.view(-1)
        label = label.view(-1)

        N = label.size(0)
        k = min(k, N)

        dcg = self._dcg_at_k(prediction, label, k)
        idcg = self._dcg_at_k(label, label, k)

        return (dcg / idcg).item()


if __name__ == "__main__":
    from datasets import load_from_disk
    ranking_model = LTRModel(len(FEATURE_NAMES))
    ranking_model.load_state_dict(torch.load("ranking_model.pth", map_location=torch.device("cuda")))
    ds = load_from_disk("msmarco-data/msmarco-doctrain")["test"]

    evaluator = ModelEvaluator(ranking_model, ds)
    evaluator.evaluate()

# def compute_metrics(
#     true_rankings: list[float], pred_rankings: list[float], k: int
# ) -> dict[str, float]:
#     labels = [tr if idx < k else 0 for idx, tr in enumerate(true_rankings)]
#     return {
#         f"mrr@{k}": mrr_at_k(labels, true_rankings),
#         f"dcg@{k}": dcg_at_k(labels, true_rankings),
#         f"ndcg@{k}": ndcg_at_k(labels, true_rankings),
#     }


# def mrr_at_k(scores, n, k: int):
#     ...


# def dcg_at_k(scores, n, k):
#     num_queries = scores.size(0)
#     dcg_list = []

#     ranks = torch.argsort(scores, dim=1, descending=True) + 1

#     for q in range(num_queries):
#         topk = ranks[q, :k]

#         dcg = 0.0
#         for i, r in enumerate(topk):
#             if r <= n:
#                 dcg += 1.0 / math.log2(i + 2)

#         dcg_list.append(dcg)

#     return sum(dcg_list) / num_queries


# def ndcg_at_k(labels: list[float], pred_rankings: list[float]) -> float:
#     return dcg_at_k(labels, pred_rankings) / dcg_at_k(labels, labels)
