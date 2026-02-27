# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset, load_from_disk
from zennit.attribution import Gradient
from zennit.composites import EpsilonPlus

from search_engine.ltr import LTRModel
from search_engine.ltr.evaluation.model_evaluator import ModelEvaluator
from search_engine.ltr.features.feature_extractor import DocumentFeatures

# %%

model = LTRModel(14)
model.load_state_dict(
    torch.load(
        "/sc/home/hubert.tomaszczak/search-engine/shared_folder/ranking_model_listwise.pth"
    )
)
model = model.to("cuda")

# %%

print(DocumentFeatures)

# %%
ds = load_from_disk(
    "/sc/projects/sci-herbrich/chair/lora-bp/search_engine/msmarco-doctrain"
)["test"]

assert isinstance(ds, Dataset)
# %%
evaluator = ModelEvaluator(model, ds)
evaluator.evaluate()
# %%
features = ds["features"][:100]
assert isinstance(features, torch.Tensor)
features = features.to("cuda")
scores = model(features)
# %%

composite = EpsilonPlus()
attributor = Gradient(model, composite)

with attributor:
    # gradient/ relevance wrt. output/class 1
    output, relevance = attributor(features, torch.ones((100, 100)).to("cuda"))

# %%
print(output.shape)
print(relevance.shape)

# %%
NUMBER_OF_SAMPLES = 20
FEATURE_NAMES = sorted([str(f) for f in DocumentFeatures])
# First 5 samples, average relevance across 100 results -> [5, 14]
avg_relevance = relevance[:, 0:NUMBER_OF_SAMPLES].mean(dim=0).cpu().numpy()  # (5, 14)

fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(
    avg_relevance,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-np.abs(avg_relevance).max(),
    vmax=np.abs(avg_relevance).max(),
)
ax.set_xticks(range(14))
ax.set_xticklabels(FEATURE_NAMES, rotation=45, ha="right")
ax.set_ylabel("Sample")
ax.set_yticks(range(NUMBER_OF_SAMPLES))
ax.set_yticklabels([f"Sample {i}" for i in range(NUMBER_OF_SAMPLES)])
ax.set_title(
    f"Average relevance per feature (first {NUMBER_OF_SAMPLES} samples, over 100 results)"
)
plt.colorbar(im, ax=ax, label="Relevance")
plt.tight_layout()
plt.show()

# %%
SAMPLE_INDEX = 1  # Which sample to visualise

# One sample: relevance across 100 results -> (100, 14)
sample_relevance = relevance[SAMPLE_INDEX].cpu().numpy()

fig, ax = plt.subplots(figsize=(12, 8))
im = ax.imshow(
    sample_relevance,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-np.abs(sample_relevance).max(),
    vmax=np.abs(sample_relevance).max(),
)
ax.set_xticks(range(14))
ax.set_xticklabels(FEATURE_NAMES, rotation=45, ha="right")
ax.set_ylabel("Result rank")
ax.set_yticks([0, 24, 49, 74, 99])
ax.set_yticklabels(["1", "25", "50", "75", "100"])
ax.set_title(f"LRP scores per feature (sample {SAMPLE_INDEX}, 100 results)")
plt.colorbar(im, ax=ax, label="Relevance")
plt.tight_layout()
plt.show()

# %%
SELECTED_SAMPLES = (80, 100)
NUMBER_OF_SAMPLES = SELECTED_SAMPLES[1] - SELECTED_SAMPLES[0]

# Highest-scoring result per sample (lowest output value = rank 1)
top_result_idx = output[SELECTED_SAMPLES[0] : SELECTED_SAMPLES[1]].argmax(
    dim=1
)  # (10,)
# LRP relevance for that result only: (10, 14)
top_relevance = (
    relevance[SELECTED_SAMPLES[0] : SELECTED_SAMPLES[1], :, :][
        torch.arange(
            relevance[SELECTED_SAMPLES[0] : SELECTED_SAMPLES[1], :, :].size(0),
            device=relevance[SELECTED_SAMPLES[0] : SELECTED_SAMPLES[1], :, :].device,
        ),
        top_result_idx,
        :,
    ]
    .cpu()
    .numpy()
)

fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(
    top_relevance,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-np.abs(top_relevance).max(),
    vmax=np.abs(top_relevance).max(),
)
ax.set_xticks(range(14))
ax.set_xticklabels(FEATURE_NAMES, rotation=45, ha="right")
ax.set_ylabel("Sample")
ax.set_yticks(range(NUMBER_OF_SAMPLES))
ax.set_yticklabels([f"Sample {i}" for i in range(NUMBER_OF_SAMPLES)])
ax.set_title("LRP relevance per feature (top-ranked result only, per sample)")
plt.colorbar(im, ax=ax, label="Relevance")
plt.tight_layout()
plt.show()

# %%
