from datasets import Dataset
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from search_engine.ltr import LTRModel, DocumentFeatures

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

            mrr_score += self._mrr_at_k(ranked_indices, labels, relevance_threshold, k)
            ndcg_score += self._ndcg_at_k(ranked_indices, labels, k)
        

        return {
            f"mrr@{k}": mrr_score / len(self.test_dataloader),
            f"ndcg@{k}": ndcg_score / len(self.test_dataloader),
        }


    def _mrr_at_k(
        self,
        prediction: torch.Tensor,
        label: torch.Tensor,
        relevance_threshold: int,
        k: int,
    ):
        prediction = prediction.view(-1)
        label = label.view(-1)

        k = min(k, label.size(0))
        relevant_docs = set(label[:relevance_threshold].long().tolist())

        for rank, doc_id in enumerate(prediction[:k], start=1):
            if doc_id.item() in relevant_docs:
                return 1.0 / rank

        return 0.0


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
    ranking_model = LTRModel(len(DocumentFeatures))
    ranking_model.load_state_dict(torch.load("ranking_model.pth", map_location=torch.device("cuda")))
    ds = load_from_disk("msmarco-data/msmarco-doctrain")["test"]

    evaluator = ModelEvaluator(ranking_model, ds)
    print(evaluator.evaluate())
