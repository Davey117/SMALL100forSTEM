#!/usr/bin/env python3
import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path


SRC_COL = "English STEM Instructional Sentence (Input X)"
TGT_COL = "Expert Tonal Translation & Morphology (Ground Truth Y)"


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def read_parallel_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        if SRC_COL not in reader.fieldnames or TGT_COL not in reader.fieldnames:
            raise ValueError(
                "CSV columns do not match expected headers. "
                f"Found: {reader.fieldnames}"
            )

        for item in reader:
            source = normalize_text(item.get(SRC_COL, ""))
            target = normalize_text(item.get(TGT_COL, ""))
            if source and target:
                rows.append({"source": source, "target": target})
    return rows


def split_rows(rows, seed: int, train_ratio=0.8, val_ratio=0.1):
    rng = random.Random(seed)
    rng.shuffle(rows)

    n = len(rows)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train = rows[:train_end]
    val = rows[train_end:val_end]
    test = rows[val_end:]
    return train, val, test


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare bilingual STEM dataset for NMT fine-tuning.")
    parser.add_argument("--input_csv", type=Path, default=Path("dataset.csv"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_parallel_rows(args.input_csv)
    if len(rows) < 100:
        raise ValueError(f"Dataset too small for reliable split: {len(rows)} rows")

    train, val, test = split_rows(rows, seed=args.seed)

    write_jsonl(args.output_dir / "train.jsonl", train)
    write_jsonl(args.output_dir / "validation.jsonl", val)
    write_jsonl(args.output_dir / "test.jsonl", test)

    print("Prepared dataset successfully")
    print(f"Total: {len(rows)}")
    print(f"Train: {len(train)}")
    print(f"Validation: {len(val)}")
    print(f"Test: {len(test)}")
    print("Sample:")
    print(json.dumps(train[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
