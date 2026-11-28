import torch

from transformers import AutoModelForSequenceClassification

from src.config import MODEL_NAME, NUM_LABELS


def build_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        dtype=torch.float32,
        id2label={
            0: "winner_model_a",
            1: "winner_model_b",
            2: "winner_tie"
        },
        label2id={
            "winner_model_a": 0,
            "winner_model_b": 1,
            "winner_tie": 2
        }
    )

    return model