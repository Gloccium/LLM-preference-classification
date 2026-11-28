import json

import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from src.config import SEED, N_SPLITS, MAX_LENGTH


TEXT_COLS = ["prompt", "response_a", "response_b"]

TARGET_COLS = [
    "winner_model_a",
    "winner_model_b",
    "winner_tie"
]


def clean_message(message):
    if message is None or not str(message).strip():
        return "[EMPTY]"

    return str(message)


def load_data(path):
    df = pd.read_csv(path)

    for col in TEXT_COLS:
        df[col] = df[col].apply(
            lambda x: [
                clean_message(msg)
                for msg in json.loads(x)
            ]
        )

    if all(col in df.columns for col in TARGET_COLS):
        df["label"] = (
            df[TARGET_COLS]
            .to_numpy()
            .argmax(axis=1)
        )

    return df


def split_data(df):
    groups = df["prompt"].apply(
        lambda x: json.dumps(x, ensure_ascii=False)
    )

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    train_idx, val_idx = next(
        splitter.split(
            X=df,
            y=df["label"],
            groups=groups
        )
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    return train_df, val_df


def allocate_budget(lengths, budget):
    allocations = [0] * len(lengths)

    while budget > 0:
        active = [
            i for i, length in enumerate(lengths)
            if allocations[i] < length
        ]

        if not active:
            break

        share = max(1, budget // len(active))

        for i in active:
            take = min(
                share,
                lengths[i] - allocations[i],
                budget
            )

            allocations[i] += take
            budget -= take

            if budget == 0:
                break

    return allocations


def tokenize_dialogue(
    row,
    tokenizer,
    max_length=MAX_LENGTH
):
    segments = []

    for prompt, response_a, response_b in zip(
        row["prompt"],
        row["response_a"],
        row["response_b"],
        strict=True
    ):
        segments.extend([
            ("[Prompt]", prompt),
            ("[Response A]", response_a),
            ("[Response B]", response_b)
        ])

    # Tokenize headers and text separately
    headers = [
        tokenizer.encode(
            header,
            add_special_tokens=False
        )
        for header, _ in segments
    ]

    contents = [
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )
        for _, text in segments
    ]

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    budget = max_length - special_tokens

    # Drop oldest turns if headers take too much space
    while (
        len(headers) > 3
        and sum(map(len, headers)) + len(headers) > budget
    ):
        headers = headers[3:]
        contents = contents[3:]

    # Reserve space for headers
    budget -= sum(map(len, headers))

    if budget < 0:
        raise ValueError("max_length is too small")

    allocations = allocate_budget(
        [len(content) for content in contents],
        budget
    )

    input_ids = []

    for header, content, limit in zip(
        headers, contents, allocations
    ):
        input_ids.extend(header)
        input_ids.extend(content[:limit])

    input_ids = (
            [tokenizer.cls_token_id]
            + input_ids
            + [tokenizer.sep_token_id]
    )

    assert len(input_ids) <= max_length

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids)
    }


class PreferenceDataset(Dataset):

    def __init__(
        self,
        df,
        tokenizer,
        max_length=MAX_LENGTH
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.has_labels = "label" in df.columns

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        item = tokenize_dialogue(
            row,
            self.tokenizer,
            self.max_length
        )

        if self.has_labels:
            item["labels"] = int(row["label"])

        return item