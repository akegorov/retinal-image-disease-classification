"""Create a patient-level split data/splits/{name}.csv and print class counts per split.

Unreadable eyes and duplicates are dropped first (src/data/quality.py); patients that
still share a photo go to one split. The csv lists kept eyes: (patient_id, eye, split).
Needs data/processed/image_stats.csv from scripts/compute_image_stats.py.
Read the result with src.data.splits.load_split_eyes(name).

Usage:
    uv run python scripts/make_split.py                         # split_v2, seed 42
    uv run python scripts/make_split.py --name split_v3 --seed 0
"""

import argparse

from src.data.image_stats import load_image_stats
from src.data.labels import LABELS, load_eyes, recompute_patient_labels
from src.data.quality import bad_eyes, duplicate_groups, find_duplicates
from src.data.splits import make_patient_split, save_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a patient-level split.")
    parser.add_argument("--name", default="split_v2", help="file name without .csv")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = load_image_stats()
    duplicates = find_duplicates(stats[stats["image_set"] == "train"])
    print(f"duplicates:\n{duplicates.to_string()}")
    all_eyes = load_eyes()
    excluded = bad_eyes(all_eyes, duplicates)
    eyes = all_eyes[~all_eyes["image"].isin(excluded["image"])]
    eyes = recompute_patient_labels(eyes.reset_index(drop=True))
    gone = sorted(set(all_eyes["patient_id"]) - set(eyes["patient_id"]))
    print(f"dropped {len(excluded)} of {len(all_eyes)} eyes, patients left out: {gone}")
    print(excluded["reason"].value_counts().to_string())
    groups = duplicate_groups(eyes, duplicates)
    linked = groups[groups.duplicated(keep=False)]
    print(
        f"patients sharing a photo, kept in one split: {[g.index.tolist() for _, g in linked.groupby(linked)]}"
    )
    split = make_patient_split(
        eyes, args.val_size, args.test_size, args.seed, groups=groups
    )
    eyes = eyes.merge(split, on="patient_id")
    save_split(eyes[["patient_id", "eye", "split"]], args.name)

    patients = eyes.drop_duplicates("patient_id")
    for title, table, cols in [
        ("patients, patient labels", patients, LABELS),
        ("eyes, eye labels", eyes, [f"eye_{label}" for label in LABELS]),
    ]:
        counts = table.groupby("split")[cols].sum()
        counts["total"] = table["split"].value_counts()
        print(f"\n{title}:\n{counts.loc[['train', 'val', 'test']].T.to_string()}")


if __name__ == "__main__":
    main()
