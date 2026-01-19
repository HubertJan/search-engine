from datasets import load_from_disk
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from search_engine.ltr import LTRModel, FEATURE_NAMES

logger = logging.getLogger("ModelTraining")
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

data_dict = load_from_disk("msmarco-data/msmarco-doctrain-features-processed")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

print(len(data_dict["train"]))

train_features = torch.stack([s["features"] for s in data_dict["train"]])
train_labels   = torch.stack([s["labels"] for s in data_dict["train"]])
validation_features = torch.stack([s["features"] for s in data_dict["validation"]]).to(device)
validation_labels   = torch.stack([s["labels"] for s in data_dict["validation"]]).to(device)

train_dataset = TensorDataset(train_features, train_labels)

batch_size = 1
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


model = LTRModel(len(FEATURE_NAMES)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

for epoch in range(50):
    total_loss = 0
    for batch_features, batch_labels in train_loader:
        # Move data to GPU
        batch_features = batch_features.to(device)
        batch_labels   = batch_labels.to(device)
        print(batch_labels)
        
        optimizer.zero_grad()
        scores = model(batch_features)
        
        # Compute probabilities
        labels_prob = F.softmax(batch_labels, dim=1)
        pred_prob   = F.softmax(scores, dim=1)
        
        # Cross-entropy loss
        loss = -torch.sum(labels_prob * torch.log(pred_prob + 1e-8)) / batch_features.size(0)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss={total_loss/len(train_loader):.4f}")

model.eval()
with torch.no_grad():
    scores = model(validation_features)
    pred_rankings = torch.argsort(scores, dim=1, descending=True)

pred_rankings = pred_rankings.cpu().tolist()
print

