from __future__ import annotations

import torch

from search_engine.ltr.models.ltr_model import LTRModel


def compute_feature_relevance(
    model: LTRModel,
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute LRP feature attributions for a batch of documents.

    Parameters
    ----------
    model:
        The LTR model in eval mode.
    features:
        Feature tensor of shape ``(1, num_docs, num_features)``.
        Will be detached and cloned internally; the caller's tensor is
        not mutated.

    Returns
    -------
    output:
        Model scores, shape ``(1, num_docs)``.
    relevance:
        Per-feature LRP relevance tensor of the same shape as *features*,
        i.e. ``(1, num_docs, num_features)``.
    """
    from zennit.attribution import Gradient
    from zennit.composites import EpsilonPlus

    inp = features.detach().clone().requires_grad_(True)

    composite = EpsilonPlus()
    attributor = Gradient(model, composite)

    with attributor:
        # attr_output shape must match model output shape: (1, num_docs)
        output, relevance = attributor(inp, torch.ones_like(inp[..., 0]))

    return output.detach(), relevance.detach()
