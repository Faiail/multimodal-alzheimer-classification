#!/usr/bin/env python3
"""
Creates a stratified 95/5 train/val split of `data/processed/brain_kg/brain_kg.parquet`
(stratified on kind + is_roi) for overfitting monitoring during KGT SBERT contrastive fine-tuning.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_brain_kg(
    input_parquet: Path,
    out_dir: Path,
    val_size: float = 0.05,
    seed: int = 42,
) -> tuple[Path, Path]:
    df = pd.read_parquet(input_parquet)
    strat_key = df["kind"].astype(str) + "_" + df["is_roi"].astype(str)

    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        random_state=seed,
        stratify=strat_key,
        shuffle=True,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"

    for split_df, target in [(train_df, train_path), (val_df, val_path)]:
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            split_df.to_parquet(tmp, index=False)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    print(
        f"[split_brain_kg] Total={len(df):,} -> "
        f"train={len(train_df):,} ({100*len(train_df)/len(df):.2f}%) | "
        f"val={len(val_df):,} ({100*len(val_df)/len(df):.2f}%)"
    )
    print(f"  train kind={train_df['kind'].value_counts().to_dict()}, is_roi={int(train_df['is_roi'].sum()):,}")
    print(f"  val   kind={val_df['kind'].value_counts().to_dict()}, is_roi={int(val_df['is_roi'].sum()):,}")
    print(f"  Saved: {train_path} & {val_path}")
    return train_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified 95/5 split of brain_kg.parquet")
    parser.add_argument("--input", default="data/processed/brain_kg/brain_kg.parquet")
    parser.add_argument("--out-dir", default="data/processed/brain_kg")
    parser.add_argument("--val-size", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_brain_kg(Path(args.input), Path(args.out_dir), val_size=args.val_size, seed=args.seed)


if __name__ == "__main__":
    main()
