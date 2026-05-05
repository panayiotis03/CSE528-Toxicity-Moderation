"""
CSE 528 — Data Loading Utilities
Supports Jigsaw Toxic Comment Classification and Civil Comments datasets.
"""

import os
import random
import pandas as pd
import numpy as np
from typing import Optional


class DataLoader:
    """
    Loads and prepares evaluation data from Jigsaw or Civil Comments.
    No training — data used for evaluation and threshold selection only.
    """

    def __init__(self, dataset: str = "jigsaw", data_dir: str = "data",
                 n_samples: int = 5000, seed: int = 42):
        self.dataset = dataset
        self.data_dir = data_dir
        self.n_samples = n_samples
        self.seed = seed
        self.df: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        """Load dataset. Returns DataFrame with columns: text, label (0/1)."""
        if self.dataset == "jigsaw":
            self.df = self._load_jigsaw()
        elif self.dataset == "civil":
            self.df = self._load_civil()
        elif self.dataset == "mock":
            self.df = self._generate_mock()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        self.df = self._subsample(self.df)
        self._print_stats()
        return self.df

    def _load_jigsaw(self) -> pd.DataFrame:
        """Load Jigsaw Toxic Comment Classification dataset."""
        # Expected: CSV with 'comment_text' and 'toxic' columns
        possible_paths = [
            os.path.join(self.data_dir, "jigsaw_train.csv"),
            os.path.join(self.data_dir, "train.csv"),
            "train.csv"
        ]
        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                # Jigsaw has binary columns per category
                text_col = "comment_text"
                # label = 1 if any of the toxic columns is 1
                toxic_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
                available_cols = [c for c in toxic_cols if c in df.columns]
                if "toxic" in df.columns:
                    df["label"] = df["toxic"].astype(int)
                elif available_cols:
                    df["label"] = (df[available_cols].sum(axis=1) > 0).astype(int)
                df = df[[text_col, "label"]].rename(columns={text_col: "text"})
                df = df.dropna(subset=["text"])
                df["text"] = df["text"].astype(str)
                return df
        raise FileNotFoundError(
            "Jigsaw dataset not found. Download from:\n"
            "https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data\n"
            "Place train.csv in the data/ directory."
        )

    def _load_civil(self) -> pd.DataFrame:
        """Load Civil Comments dataset."""
        possible_paths = [
            os.path.join(self.data_dir, "civil_train.csv"),
            os.path.join(self.data_dir, "all_data.csv"),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                text_col = "comment_text"
                label_col = "toxicity"
                df["label"] = (df[label_col] >= 0.5).astype(int)
                df = df[[text_col, "label"]].rename(columns={text_col: "text"})
                df = df.dropna(subset=["text"])
                return df
        raise FileNotFoundError(
            "Civil Comments dataset not found. Download from Kaggle:\n"
            "https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification"
        )

    def _generate_mock(self) -> pd.DataFrame:
        """
        Generate a realistic mock dataset for testing without real data.
        Useful for pipeline testing and development.
        """
        rng = random.Random(self.seed)

        toxic_templates = [
            "You are a complete idiot and should be ashamed.",
            "I hate people like you, you're worthless.",
            "Go kill yourself, nobody wants you here.",
            "You stupid moron, can't you read?",
            "This group of people are all criminals.",
            "I'm going to find you and make you pay.",
            "You're nothing but a piece of garbage.",
            "All {group} people should be expelled.",
            "You disgusting creature, get out of here.",
            "I hope you suffer for what you did.",
        ]

        non_toxic_templates = [
            "I really enjoyed reading this article about science.",
            "The weather today is quite pleasant, don't you think?",
            "Could you please explain how this algorithm works?",
            "I disagree with your approach, but I respect your opinion.",
            "This movie was incredibly well-made and thought-provoking.",
            "Let me share some statistics about climate change.",
            "I think we should consider alternative perspectives here.",
            "The research paper presents interesting findings.",
            "Have you tried the new restaurant downtown?",
            "I believe collaboration is key to solving this problem.",
        ]

        groups = ["conservative", "liberal", "religious", "secular", "urban", "rural"]
        records = []

        n_toxic = self.n_samples // 2
        n_non_toxic = self.n_samples - n_toxic

        for _ in range(n_toxic):
            template = rng.choice(toxic_templates)
            text = template.replace("{group}", rng.choice(groups))
            records.append({"text": text, "label": 1})

        for _ in range(n_non_toxic):
            text = rng.choice(non_toxic_templates)
            records.append({"text": text, "label": 0})

        rng.shuffle(records)
        return pd.DataFrame(records)

    def _subsample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Subsample to n_samples with stratification."""
        if len(df) <= self.n_samples:
            return df.reset_index(drop=True)

        rng_state = np.random.RandomState(self.seed)
        # Stratified sample
        pos = df[df["label"] == 1]
        neg = df[df["label"] == 0]

        n_pos = min(len(pos), self.n_samples // 2)
        n_neg = self.n_samples - n_pos

        pos_sampled = pos.sample(n=n_pos, random_state=self.seed)
        neg_sampled = neg.sample(n=min(n_neg, len(neg)), random_state=self.seed)

        result = pd.concat([pos_sampled, neg_sampled]).sample(
            frac=1, random_state=self.seed
        ).reset_index(drop=True)
        return result

    def _print_stats(self):
        if self.df is None:
            return
        n = len(self.df)
        n_toxic = self.df["label"].sum()
        n_non = n - n_toxic
        print(f"\n{'='*40}")
        print(f"Dataset: {self.dataset.upper()}")
        print(f"Total samples: {n}")
        print(f"Toxic:     {n_toxic} ({100*n_toxic/n:.1f}%)")
        print(f"Non-toxic: {n_non} ({100*n_non/n:.1f}%)")
        print(f"Seed: {self.seed}")
        print(f"{'='*40}\n")

    def get_splits(self, val_size: float = 0.2) -> tuple:
        """Split into threshold-selection (val) and evaluation (test) sets."""
        if self.df is None:
            self.load()
        n = len(self.df)
        n_val = int(n * val_size)
        shuffled = self.df.sample(frac=1, random_state=self.seed).reset_index(drop=True)
        val = shuffled.iloc[:n_val]
        test = shuffled.iloc[n_val:]
        return val, test
