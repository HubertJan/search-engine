from datasets import Dataset, load_from_disk
import logging
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from search_engine.ltr.features.feature_extractor import DocumentFeatures
from search_engine.ltr.models.ltr_model import LTRModel

logger = logging.getLogger("ModelEvaluation")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


class ModelEvaluator():
    def __init__(self, ltr_model: LTRModel, test_split: Dataset):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ltr_model.to(self.device)
        self.test_split = test_split


    def evaluate(self, k: int = 10) -> dict[str, float]:
        logger.info("Loading test split...")
        self.test_split.set_format(type="torch", columns=["features", "labels"])
        self.test_dataloader = DataLoader(self.test_split, shuffle=False)

        self.model.eval()
        ndcg_score, mrr_score = 0.0, 0.0
        for batch in tqdm(self.test_dataloader, desc="Evaluating"):
            features = batch["features"].to(self.device)
            labels = batch["labels"].to(self.device)

            with torch.no_grad():
                scores = self.model(features)
                ranked_indices = torch.argsort(scores, descending=False)

            mrr_score += self._mrr_at_k(ranked_indices, labels, k)
            ndcg_score += self._ndcg_at_k(ranked_indices, labels, k)
        
        result = {
            f"mrr@{k}": mrr_score / len(self.test_dataloader),
            f"ndcg@{k}": ndcg_score / len(self.test_dataloader),
        }
        logger.info(
            f"mrr@{k} {result[f"mrr@{k}"]:.5f} | "
            f"ndcg@{k} {result[f"ndcg@{k}"]:.5f}"
        )
        return result


    def _mrr_at_k(
        self,
        ranked_indices: torch.Tensor,
        labels: torch.Tensor,
        k: int,
    ) -> float:
        ranked_indices = ranked_indices.view(-1)
        labels = labels.view(-1)
        k = min(k, ranked_indices.size(0))

        for rank, doc_idx in enumerate(ranked_indices[:k], start=1):
            if labels[doc_idx] == 1:
                return 1.0 / rank

        return 0.0


    def _dcg_at_k(
        self,
        ranked_indices: torch.Tensor,
        labels: torch.Tensor,
        k: int
    ) -> torch.Tensor:
        ranked_indices = ranked_indices.view(-1)
        labels = labels.view(-1)
        k = min(k, labels.size(0))

        relevance = labels[ranked_indices[:k]].float()
        positions = torch.arange(1, k + 1, device=self.device).float()
        discounts = torch.log2(positions + 1)

        return ((2 ** relevance - 1) / discounts).sum()


    def _ndcg_at_k(
        self,
        ranked_indices: torch.Tensor,
        labels: torch.Tensor,
        k: int
    ) -> float:
        ranked_indices = ranked_indices.view(-1)
        labels = labels.view(-1)

        ideal_ranked_indices = torch.argsort(labels, descending=True)
        dcg = self._dcg_at_k(ranked_indices, labels, k)
        idcg = self._dcg_at_k(ideal_ranked_indices, labels, k)

        return 0.0 if idcg == 0 else (dcg / idcg).item()


if __name__ == "__main__":
    model_path = Path("/sc/projects/sci-herbrich/chair/lora-bp/search_engine")
    # model_path = Path(__file__).parents[1] / "ranking_model_pairwise_human.pth"
    ranking_model = LTRModel(len(DocumentFeatures))
    ranking_model.load_state_dict(torch.load(model_path, map_location=torch.device("cuda")))

    ds_path = Path(__file__).parents[4] / "msmarco-data" / "msmarco-doctrain-ltr"
    ds = load_from_disk(ds_path)["test"]

    ModelEvaluator(ranking_model, ds).evaluate()
