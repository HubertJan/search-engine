from transformers import (
    AutoTokenizer,
)

from search_engine.splade.splade import SPLADEEncoder, predict_splade_tokens

MODEL_PATH = "distilbert-base-uncased"

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
    )
    model = SPLADEEncoder(MODEL_PATH)
    r = predict_splade_tokens(
        model,
        tokenizer,
        "This is a good day",
    )

    print(r)
