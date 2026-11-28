import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)

from tqdm.auto import tqdm

from src.config import (
    DATA_DIR,
    CHECKPOINT_DIR,
    SUBMISSION_DIR,
    DEVICE,
    USE_AMP,
    DEBUG
)

from src.dataset import (
    load_data,
    PreferenceDataset,
    TARGET_COLS
)


@torch.inference_mode()
def predict(model, loader):

    model.eval()

    all_probs = []

    for batch in tqdm(loader, desc="Inference"):

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):
            outputs = model(**batch)

        probs = torch.softmax(
            outputs.logits.float(),
            dim=-1
        )

        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0)


def main():

    checkpoint_name = (
        "debug_model" if DEBUG else "best_model"
    )

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {checkpoint_path}")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path,
        dtype=torch.float32,
        local_files_only=True
    ).to(DEVICE)

    # Load test data
    test_df = load_data(DATA_DIR / "test.csv")

    test_dataset = PreferenceDataset(
        test_df,
        tokenizer
    )

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    # Predictions
    probs = predict(model, test_loader)

    # Submission
    submission = pd.DataFrame(
        probs,
        columns=TARGET_COLS
    )

    submission.insert(
        0,
        "id",
        test_df["id"].to_numpy()
    )

    # Sanity checks
    assert len(submission) == len(test_df)
    assert probs.shape == (len(test_df), 3)
    assert np.isfinite(probs).all()
    assert (probs >= 0).all()
    assert np.allclose(probs.sum(axis=1), 1.0)

    SUBMISSION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = SUBMISSION_DIR / "submission.csv"

    submission.to_csv(
        save_path,
        index=False
    )

    print(submission.head())
    print(f"Submission saved: {save_path}")


if __name__ == "__main__":
    main()