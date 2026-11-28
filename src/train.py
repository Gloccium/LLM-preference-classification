import math
import random

import numpy as np
import torch

from torch.utils.data import DataLoader
from torch.optim import AdamW

from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup
)

from tqdm.auto import tqdm

from src.config import (
    DATA_DIR,
    CHECKPOINT_DIR,
    MODEL_NAME,
    DEVICE,
    SEED,
    BATCH_SIZE,
    GRAD_ACCUM_STEPS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EPOCHS,
    WARMUP_RATIO,
    MAX_GRAD_NORM,
    PATIENCE,
    USE_AMP,
    DEBUG,
    DEBUG_SIZE
)

from src.dataset import (
    load_data,
    split_data,
    PreferenceDataset
)

from src.model import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_samples = 0
    accumulated_samples = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for step, batch in enumerate(progress):

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        batch_size = batch["labels"].size(0)

        # Forward pass
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):
            outputs = model(**batch)
            loss = outputs.loss

        # Backward pass
        scaler.scale(loss * batch_size).backward()
        accumulated_samples += batch_size

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Gradient accumulation
        should_update = (
            (step + 1) % GRAD_ACCUM_STEPS == 0
            or (step + 1) == len(loader)
        )

        if should_update:

            scaler.unscale_(optimizer)

            # Average accumulated gradients
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(accumulated_samples)

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM
            )

            # Optimizer step
            previous_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            # Skip scheduler if AMP skipped optimizer step
            if scaler.get_scale() >= previous_scale:
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            accumulated_samples = 0

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}"
        )

    return total_loss / total_samples


@torch.no_grad()
def validate(model, loader):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_probs = []
    all_labels = []

    for batch in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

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

        labels = batch["labels"]
        batch_size = labels.size(0)

        probs = torch.softmax(
            outputs.logits.float(),
            dim=-1
        )

        total_loss += outputs.loss.item() * batch_size
        total_samples += batch_size

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    predictions = probs.argmax(axis=1)

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )
    }


def main():

    seed_everything(SEED)

    print(f"Device: {DEVICE}")
    print(f"AMP: {USE_AMP}")
    print(f"Debug mode: {DEBUG}")

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load and split data
    df = load_data(DATA_DIR / "train.csv")

    train_df, val_df = split_data(df)

    if DEBUG:
        train_df = train_df.sample(
            n=min(DEBUG_SIZE, len(train_df)),
            random_state=SEED
        ).reset_index(drop=True)

        val_df = val_df.sample(
            n=min(64, len(val_df)),
            random_state=SEED
        ).reset_index(drop=True)

    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # Datasets
    train_dataset = PreferenceDataset(
        train_df,
        tokenizer
    )

    val_dataset = PreferenceDataset(
        val_df,
        tokenizer
    )

    # Dynamic padding
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt"
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    # Model
    model = build_model().to(DEVICE)

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Scheduler
    updates_per_epoch = math.ceil(
        len(train_loader) / GRAD_ACCUM_STEPS
    )

    total_steps = updates_per_epoch * EPOCHS

    warmup_steps = int(
        total_steps * WARMUP_RATIO
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Mixed precision
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    print(f"Total optimizer steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    checkpoint_name = (
        "debug_model" if DEBUG else "best_model"
    )

    save_path = CHECKPOINT_DIR / checkpoint_name

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler
        )

        metrics = validate(
            model,
            val_loader
        )

        val_loss = metrics["loss"]

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Log Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {metrics['accuracy']:.4f}")
        print(f"Val Macro F1: {metrics['f1']:.4f}")

        # Checkpointing
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

            print("Best model saved")

        else:
            epochs_without_improvement += 1

            print(
                "No improvement:",
                epochs_without_improvement
            )

        # Early stopping
        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered")
            break

    print(f"\nBest Val Log Loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {save_path}")


if __name__ == "__main__":
    main()