import csv
from datasets import DatasetDict, load_from_disk
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import Callable, Literal

from search_engine.ltr.evaluation.model_evaluator import ModelEvaluator
from search_engine.ltr.models.ltr_model import LTRModel
from search_engine.ltr.training.loss_functions import listwise_loss, pairwise_margin_loss

logger = logging.getLogger("ModelTrainer")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DEFAULT_LRS = [5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6]
DEFAULT_LOSS_EPOCH_GRID = [(listwise_loss, 300), (pairwise_margin_loss, 50)]


class ModelTrainer():
    def __init__(
        self,
        model_type: type[nn.Module],
        dataset_path: Path,
        batch_size: int = 1024
    ):
        self.model_type: type[nn.Module] = model_type
        self.batch_size: int             = batch_size
        self.data_dict: DatasetDict      = self._load_data_dict(dataset_path)
        self.train_loader: DataLoader    = self._get_dataloader("train")
        self.val_loader: DataLoader      = self._get_dataloader("validation")
        self.device                      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")


    def _load_data_dict(self, data_dict_path: Path):
        data_dict = load_from_disk(data_dict_path)
        assert isinstance(data_dict, DatasetDict), \
            "Provided dataset_path does not correspond to a vaild DatasetDict."
        assert isinstance(data_dict, DatasetDict), \
            f"Split mismatch:\n" \
            f"Found {list(data_dict.keys())}\n" \
            f"Expected ['train', 'validation', 'test']"
        logger.info(
            f"Found DatasetDict:\n" \
            f"  -> Train split:      {len(data_dict['train'])} queries\n" \
            f"  -> Validation split: {len(data_dict['validation'])} queries\n" \
            f"  -> Test split:       {len(data_dict['test'])} queries\n" \
        )
        return data_dict


    def _get_dataloader(self, split: Literal['train', "validation"]) -> DataLoader:
        logger.info(f"Preparing {split} split...")
        features = torch.stack([s["features"] for s in self.data_dict[split]])
        labels = torch.stack([s["labels"] for s in self.data_dict[split]])
        data_loader = DataLoader(
            TensorDataset(features, labels),
            batch_size=self.batch_size,
            shuffle=True
        )
        logger.info(f"Preparing {split} split completed.")

        return data_loader


    def train_model(
        self,
        epochs: int,
        learning_rate: float,
        loss_function: Callable,
        save_path: str | None = None,
    ) -> list[tuple[int, float, float]]:
        num_input_features = self.data_dict["train"][0]["features"].shape[1]
        model = self.model_type(num_input_features).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        train_log = []

        for epoch in range(epochs):
            model.train()
            total_train_loss = 0

            for batch_features, batch_labels in self.train_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad()
                loss = loss_function(model(batch_features), batch_labels)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(self.train_loader)

            model.eval()
            total_val_loss = 0

            with torch.no_grad():
                for batch_features, batch_labels in self.val_loader:
                    batch_features = batch_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    loss = loss_function(model(batch_features), batch_labels)
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / len(self.val_loader)

            logger.info(
                f"Epoch {epoch + 1:03d} | "
                f"Train: {avg_train_loss:.4f} | "
                f"Val: {avg_val_loss:.4f}"
            )

            train_log.append((epoch + 1, avg_train_loss, avg_val_loss))

        if save_path is not None:
            torch.save(model.state_dict(), f"{save_path}.pth")

        return train_log


    def generate_hyperparameter_grid(
        self,
        csv_path: Path,
        evaluation_csv_path: Path,
        ranking_model_dir: Path,
        learning_rates: list[float] = DEFAULT_LRS,
        loss_epoch_grid: list[tuple[Callable, int]] = DEFAULT_LOSS_EPOCH_GRID
    ):
        ranking_model_dir.mkdir(parents=True, exist_ok=True)

        with open(csv_path, "w", newline="") as f, \
             open(evaluation_csv_path, "w", newline="") as eval_f:
            writer = csv.writer(f)
            writer.writerow([
                "loss_function",
                "learning_rate",
                "epoch",
                "train_loss",
                "val_loss",
            ])
            f.flush()

            eval_writer = csv.writer(eval_f)
            eval_writer.writerow([
                "loss_function",
                "learning_rate",
                "epochs",
                "model_path",
                "mrr@10",
                "ndcg@10",
            ])
            eval_f.flush()

            for loss_fn, epochs in loss_epoch_grid:
                for lr in learning_rates:
                    model_name = f"{loss_fn.__name__}_lr{lr}_ep{epochs}"
                    model_path = ranking_model_dir / f"{model_name}.pth"

                    train_log = self.train_model(
                        epochs=epochs,
                        learning_rate=lr,
                        loss_function=loss_fn,
                        save_path=ranking_model_dir / model_name,
                    )

                    for epoch, train_loss, val_loss in train_log:
                        writer.writerow([
                            loss_fn.__name__,
                            lr,
                            epoch,
                            train_loss,
                            val_loss,
                        ])
                        f.flush()

                    # Evaluate the trained model
                    num_input_features = self.data_dict["train"][0]["features"].shape[1]
                    model = self.model_type(num_input_features)
                    model.load_state_dict(torch.load(model_path, map_location=self.device))
                    evaluator = ModelEvaluator(model, self.data_dict["test"])
                    metrics = evaluator.evaluate(k=10)

                    eval_writer.writerow([
                        loss_fn.__name__,
                        lr,
                        epochs,
                        str(model_path),
                        metrics["mrr@10"],
                        metrics["ndcg@10"],
                    ])
                    eval_f.flush()


if __name__ == "__main__":
    experiments_dir = Path(__file__).parents[1] / "experiments"
    trainer = ModelTrainer(LTRModel, Path("msmarco-data/msmarco-doctrain-ltr-large-test"))

    # trainer.generate_hyperparameter_grid(
    #     csv_path=experiments_dir / "hyperparameter_grid.csv",
    #     evaluation_csv_path=experiments_dir / "evaluation_results.csv",
    #     ranking_model_dir=experiments_dir / "ranking_models",
    # )

    # trainer.train_model(
    #     epochs=200,
    #     learning_rate=2e-5,
    #     loss_function=listwise_loss,
    #     save_path=Path(__file__).parents[1] / "ranking_model_listwise_200"
    # )

    trainer.train_model(
        epochs=50,
        learning_rate=2e-5,
        loss_function=pairwise_margin_loss,
        save_path=Path(__file__).parents[1] / "ranking_model_pairwise_50"
    )

    
    from search_engine.ltr.features.feature_extractor import DocumentFeatures

    model_path = Path(__file__).parents[1] / "ranking_model_pairwise_pairwise_50.pth"
    ranking_model = LTRModel(len(DocumentFeatures))
    ranking_model.load_state_dict(torch.load(model_path, map_location=torch.device("cuda")))

    ds_path = Path(__file__).parents[4] / "msmarco-data" / "msmarco-doctrain-ltr-large-test"
    ds = load_from_disk(ds_path)["test"]

    ModelEvaluator(ranking_model, ds).evaluate()