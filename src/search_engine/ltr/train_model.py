import csv
from typing import Callable
from datasets import load_from_disk
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from search_engine.ltr import LTRModel, FEATURE_NAMES

def listwise_loss(scores, labels):
    labels_prob = F.softmax(labels, dim=1)
    pred_prob   = F.log_softmax(scores, dim=1)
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


BATCH_SIZE = 1024
LR_GRID = [5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 5e-6]
LOSS_GRID = [(listwise_loss, 200), (pairwise_margin_loss, 100)]
LOSS_CSV = "ranker_loss.csv"


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    loss_function: Callable,
    device: torch.device,
    save_path: str | None = None,
):
    model = LTRModel(len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = []

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0

        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels   = batch_labels.to(device)

            optimizer.zero_grad()
            loss = loss_function(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # validation
        model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(device)
                batch_labels   = batch_labels.to(device)
                loss = loss_function(model(batch_features), batch_labels)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(
            f"Epoch {epoch+1:03d} | "
            f"Train: {avg_train_loss:.4f} | "
            f"Val: {avg_val_loss:.4f}"
        )

        history.append((epoch + 1, avg_train_loss, avg_val_loss))
    
    if save_path is not None:
        torch.save(model.state_dict(), f"{save_path}.pth")

    return history


if __name__ == "__main__":
    logger = logging.getLogger("ModelTraining")
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    data_dict = load_from_disk("msmarco-data/msmarco-doctrain-features-processed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Training on {len(data_dict["train"])} different queries.")

    train_features = torch.stack([s["features"] for s in data_dict["train"]])
    train_labels   = torch.stack([s["labels"] for s in data_dict["train"]])
    train_dataset = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    val_features = torch.stack([s["features"] for s in data_dict["validation"]])
    val_labels   = torch.stack([s["labels"] for s in data_dict["validation"]])
    val_dataset  = TensorDataset(val_features, val_labels)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    history = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=50,
        learning_rate=5e-5,
        loss_function=pairwise_margin_loss,
        device=device,
        save_path="ranking_model"
    )

    # with open(LOSS_CSV, "w", newline="") as f:
    #     writer = csv.writer(f)
    #     writer.writerow([
    #         "loss_name",
    #         "epochs",
    #         "learning_rate",
    #         "epoch",
    #         "train_loss",
    #         "val_loss",
    #     ])
    #     f.flush()

    #     for loss_fn, epochs in LOSS_GRID:
    #         loss_name = loss_fn.__name__

    #         for lr in LR_GRID:
    #             logger.info(
    #                 f"Training | loss={loss_name} | epochs={epochs} | lr={lr}"
    #             )

    #             history = train_model(
    #                 train_loader=train_loader,
    #                 val_loader=val_loader,
    #                 epochs=epochs,
    #                 learning_rate=lr,
    #                 loss_function=loss_fn,
    #                 device=device,
    #             )

    #             for epoch, train_loss, val_loss in history:
    #                 writer.writerow([
    #                     loss_name,
    #                     epochs,
    #                     lr,
    #                     epoch,
    #                     train_loss,
    #                     val_loss,
    #                 ])
    #                 f.flush()
