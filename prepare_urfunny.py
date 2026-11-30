"""Convert the UR-FUNNY pickles (MultiBench format) into a small, clean CSV.

Inputs (not in git, 1.2 GB):
  data/urfunny/urfunny_raw_punchlines.pkl  (originally humor_raw_text.pkl)
      {id: [punchline tokens]}  (lowercase, no punctuation, no context)
  data/urfunny/urfunny_raw_features.pkl    (originally humor.pkl)
      {"train"/"valid"/"test": {"id", "labels", "audio", "vision", "text"}}
      Only "id", "labels" and the split are used; the audio/vision/word-vector
      features are not needed for text-only classification.

Output: data/urfunny/urfunny_clean.csv with columns id, text, label, split (official train/valid/test split).

Cleaning:
  1. Join tokens into one string.
  2. Drop texts shorter than --min_words words (default 3). One- and two-word items
     ("okay", "boy", "no pressure") carry almost no textual signal; their humour comes from
     delivery, and one-word items are skewed towards "humorous" (84 vs 39), a shortcut a
     classifier could learn.
  3. Drop texts that appear with both labels.
  4. Keep one copy of texts repeated within a split, and drop valid/test items whose text
     also appears in train (prevents train/test leakage).

Usage: python prepare_urfunny.py   (defaults point at data/urfunny/)
"""
import argparse
import os
import pickle

import pandas as pd

SPLIT_ORDER = ["train", "valid", "test"]
URFUNNY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "urfunny")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(URFUNNY_DIR, "urfunny_raw_punchlines.pkl"))
    ap.add_argument("--feats", default=os.path.join(URFUNNY_DIR, "urfunny_raw_features.pkl"))
    ap.add_argument("--out", default=os.path.join(URFUNNY_DIR, "urfunny_clean.csv"))
    ap.add_argument("--min_words", type=int, default=3)
    args = ap.parse_args()

    with open(args.raw, "rb") as f:
        raw = pickle.load(f)
    with open(args.feats, "rb") as f:
        feats = pickle.load(f)  # ~1.2 GB; only ids/labels are kept

    rows = []
    for split_name in SPLIT_ORDER:
        d = feats[split_name]
        for i, y in zip(d["id"].ravel().astype(int), d["labels"].ravel().astype(int)):
            rows.append({"id": i, "text": " ".join(map(str, raw[i])).strip(), "label": y,
                         "split": split_name})
    del feats
    df = pd.DataFrame(rows)
    print(f"loaded {len(df)} items: {df['split'].value_counts().reindex(SPLIT_ORDER).to_dict()}")

    def drop(mask, reason):
        nonlocal df
        print(f"  drop {int(mask.sum()):4d}  {reason}")
        df = df[~mask]

    drop(df["text"].str.split().str.len() < args.min_words, f"fewer than {args.min_words} words")
    drop(df.groupby("text")["label"].transform("nunique") > 1, "same text with both labels")
    drop(df.duplicated(subset=["split", "text"]), "repeated within the same split")
    train_texts = set(df.loc[df["split"] == "train", "text"])
    drop((df["split"] != "train") & df["text"].isin(train_texts), "valid/test text also in train")
    # A text could still be in both valid and test; keep it in valid only.
    valid_texts = set(df.loc[df["split"] == "valid", "text"])
    drop((df["split"] == "test") & df["text"].isin(valid_texts), "test text also in valid")

    df = df.reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"\nwrote {len(df)} items to {args.out}")
    summary = df.groupby("split")["label"].agg(n="size", pos_rate="mean").reindex(SPLIT_ORDER)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
