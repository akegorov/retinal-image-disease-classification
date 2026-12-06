"""Patient-level train / val / test splits, saved as data/splits/{name}.csv."""

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from src.data.labels import LABELS, load_eyes, recompute_patient_labels
from src.utils.paths import SPLITS_DIR


def _holdout(y: np.ndarray, size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (rest, holdout) of one multilabel-stratified split of label matrix y."""
    splitter = MultilabelStratifiedShuffleSplit(1, test_size=size, random_state=seed)
    return next(splitter.split(y, y))


def make_patient_split(
    eyes: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    groups: pd.Series | None = None,
) -> pd.DataFrame:
    """Split patients into train / val / test, stratified on patient labels N..O.

    Sizes are fractions of all patients (of all groups if ``groups`` is given).
    groups: optional Series patient_id -> group id (e.g. ``duplicate_groups``); patients
    of one group share a split and are stratified as one unit with the union of their
    labels. Patients missing from it form their own group. Returns (patient_id, split),
    one row per patient, so both eyes of a patient always share a split.
    """
    patients = eyes.drop_duplicates("patient_id").set_index("patient_id").sort_index()
    group = pd.Series(patients.index, index=patients.index)
    if groups is not None:
        group.update(groups)
    units = patients[LABELS].groupby(group.to_numpy()).max()
    units["N"] = (units[LABELS[1:]].sum(axis=1) == 0).astype(int)
    y = units.to_numpy()
    rest, test = _holdout(y, test_size, seed)
    _, val = _holdout(y[rest], val_size / (1 - test_size), seed)

    split = np.full(len(y), "train", dtype=object)
    split[rest[val]] = "val"
    split[test] = "test"
    unit_split = pd.Series(split, index=units.index)
    return pd.DataFrame(
        {
            "patient_id": patients.index.to_numpy(),
            "split": unit_split.loc[group.to_numpy()].to_numpy(),
        }
    )


def save_split(split: pd.DataFrame, name: str) -> None:
    """Save a split to data/splits/{name}.csv."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLITS_DIR / f"{name}.csv", index=False)


def load_split(name: str) -> pd.DataFrame:
    """Load data/splits/{name}.csv.

    split_v1: (patient_id, split) for all patients; split_v2 and later:
    (patient_id, eye, split) for kept eyes only.
    """
    return pd.read_csv(SPLITS_DIR / f"{name}.csv")


def load_split_eyes(name: str, eyes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Eyes of a split ready for training: load_eyes() + ``split`` column.

    Eyes not in the split are dropped, patient labels are rebuilt from the rest.
    """
    eyes = load_eyes() if eyes is None else eyes
    split = load_split(name)
    on = [c for c in ("patient_id", "eye") if c in split.columns]
    kept = eyes.merge(split, on=on, validate="1:1" if "eye" in on else "m:1")
    return recompute_patient_labels(kept)
