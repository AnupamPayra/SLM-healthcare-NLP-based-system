"""Cross-split data contamination and difficulty audit for MeDAL splits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEDUP_THRESHOLD  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CURATED_TEST_PATH = PROJECT_ROOT / "data" / "curated" / "custom_test_100.csv"


def check_split_overlap(
    train_df: pd.DataFrame,
    other_df: pd.DataFrame,
    other_name: str,
    threshold: float = DEDUP_THRESHOLD,
) -> dict[str, float | int]:
    """Check abstract ID overlap, exact context overlap, and max TF-IDF similarity."""
    shared_ids = 0
    if "abstract_id" in train_df.columns and "abstract_id" in other_df.columns:
        shared_ids = len(set(train_df["abstract_id"]) & set(other_df["abstract_id"]))

    shared_ctx = len(
        set(train_df["context"].str.lower()) & set(other_df["context"].str.lower())
    )

    vectorizer = TfidfVectorizer(lowercase=True, dtype=np.float32)
    train_vec = vectorizer.fit_transform(train_df["context"])
    other_vec = vectorizer.transform(other_df["context"])
    max_sims = cosine_similarity(other_vec, train_vec).max(axis=1)

    near_dups = int((max_sims >= threshold).sum())
    max_sim = float(max_sims.max())

    print(f"\n=== Train vs. {other_name} ({len(other_df)} rows) ===")
    print(f"Shared abstract_id     : {shared_ids}")
    print(f"Shared exact context   : {shared_ctx}")
    print(f"Max TF-IDF similarity  : {max_sim:.4f} (threshold={threshold})")
    print(f"Near-duplicates >= {threshold}: {near_dups}")

    return {
        "shared_ids": shared_ids,
        "shared_ctx": shared_ctx,
        "max_sim": max_sim,
        "near_dups": near_dups,
    }


def main() -> None:
    """Run contamination and ambiguity checks across processed and curated splits."""
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    print(
        f"Loaded splits -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    val_res = check_split_overlap(train_df, val_df, "val")
    test_res = check_split_overlap(train_df, test_df, "test")

    train_abbrs = set(train_df["abbreviation"])
    train_pairs = set(zip(train_df["abbreviation"], train_df["label"]))
    meanings_per_abbr = train_df.groupby("abbreviation")["label"].nunique()
    ambiguous_abbrs = set(meanings_per_abbr[meanings_per_abbr > 1].index)

    print("\n=== Ambiguity & Seen/Unseen Breakdown (Test Set) ===")
    print(
        f"Test abbreviations seen in train      : "
        f"{int(test_df['abbreviation'].isin(train_abbrs).sum())}/{len(test_df)}"
    )
    print(
        f"Test (abbr, label) pairs seen in train: "
        f"{sum((a, l) in train_pairs for a, l in zip(test_df['abbreviation'], test_df['label']))}/{len(test_df)}"
    )
    print(f"Ambiguous abbrs (>1 meaning) in train : {len(ambiguous_abbrs)}")
    print(
        f"Test rows with ambiguous abbreviation : "
        f"{int(test_df['abbreviation'].isin(ambiguous_abbrs).sum())}/{len(test_df)}"
    )

    if CURATED_TEST_PATH.exists():
        curated_df = pd.read_csv(CURATED_TEST_PATH)
        curated_res = check_split_overlap(train_df, curated_df, "custom_test_100")
        assert curated_res["shared_ctx"] == 0, "Curated test set overlaps with train!"
        assert curated_res["near_dups"] == 0, "Curated test set has near-duplicates with train!"

    assert val_res["shared_ids"] == 0 and test_res["shared_ids"] == 0
    assert val_res["shared_ctx"] == 0 and test_res["shared_ctx"] == 0
    assert val_res["near_dups"] == 0 and test_res["near_dups"] == 0
    print("\nAll contamination checks PASSED.")


if __name__ == "__main__":
    main()
