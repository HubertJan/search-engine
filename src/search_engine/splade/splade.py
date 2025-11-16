import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    PreTrainedTokenizer,
)


class SPLADEHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()

        self.decoder = nn.Linear(
            hidden_size,
            vocab_size,
            bias=True,
        )

    def forward(self, sequence_output: torch.Tensor):
        w_ij = self.decoder(sequence_output)

        log_saturated_w_ij = torch.log(1 + torch.relu(w_ij))
        v_j = torch.sum(log_saturated_w_ij, dim=1)

        return v_j


class SPLADEEncoder(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
        )

        self.config = AutoConfig.from_pretrained(
            model_name_or_path,
        )
        self.splade_head = SPLADEHead(
            self.config.hidden_size,
            self.config.vocab_size,
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        return self.splade_head(outputs.last_hidden_state)


def predict_splade_tokens(
    model: SPLADEEncoder,
    tokenizer: PreTrainedTokenizer,
    query_text: str,
) -> dict[str, float]:
    inputs = tokenizer(
        query_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )

    with torch.no_grad():
        query_sparse_vector = model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        )

    v_j = query_sparse_vector.squeeze(0)

    active_indices = torch.nonzero(v_j).squeeze(1)

    sparse_vector_data = {}
    for idx in active_indices:
        token_id = idx.item()
        weight = v_j[token_id].item()
        sparse_vector_data[token_id] = weight

    decoded_tokens = {
        tokenizer.convert_ids_to_tokens(token_id): weight
        for token_id, weight in sparse_vector_data.items()
    }

    sorted_tokens = dict(
        sorted(decoded_tokens.items(), key=lambda item: item[1], reverse=True)
    )

    return sorted_tokens
