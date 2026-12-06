"""Remove duplicate and unreadable eyes before training (eda/data-overview.ipynb, 3.1-3.3).

Reasons an eye is dropped (``bad_eyes``):
- ``unreadable``: only quality keywords, at least one of them in UNREADABLE_KEYWORDS;
- ``duplicate``: second copy of a photo whose two patients agree on age, sex and the
  eye's labels (the copy of the patient with the smaller ID is kept);
- ``conflicting_copy``: all eyes of both patients whose copies disagree on age, sex or
  the eye's labels (we cannot tell which record is right).
Patients that still share a photo after that go to one split (``duplicate_groups``).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.images import fundus_mask, load_canonical
from src.data.labels import LABELS, QUALITY_KEYWORDS, recompute_patient_labels
from src.utils.paths import TRAIN_IMAGES_DIR

UNREADABLE_KEYWORDS = frozenset(
    {
        "low image quality",
        "optic disk photographically invisible",
        "no fundus image",
        "anterior segment image",
    }
)
# Images whose quality keyword is wrong: kept, the keyword is ignored (EDA 3.2).
KEYWORD_ERRORS = frozenset({"4580_left.jpg"})  # "no fundus image" on a normal fundus
MAX_HASH_DIST = 5.0
MIN_VESSEL_CORR = 0.5


def is_unreadable(eyes: pd.DataFrame) -> pd.Series:
    """Eyes whose keywords are only quality remarks, at least one saying "unreadable".

    Images in KEYWORD_ERRORS are never unreadable.
    """
    only_bad_quality = eyes["keywords"].map(
        lambda kws: (
            set(kws) <= QUALITY_KEYWORDS and bool(set(kws) & UNREADABLE_KEYWORDS)
        )
    )
    return only_bad_quality & ~eyes["image"].isin(KEYWORD_ERRORS)


def _vessels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass green channel (vessels) of the 512 canonical image and its inner mask."""
    img = load_canonical(path, 512)
    green = img[..., 1].astype(np.float32)
    band = cv2.GaussianBlur(green, (0, 0), 1.5) - cv2.GaussianBlur(green, (0, 0), 6)
    radius = cv2.distanceTransform(fundus_mask(img).astype(np.uint8), cv2.DIST_L2, 5)
    return band, radius > 0.15 * radius.max()


def vessel_corr(path_a: Path, path_b: Path, max_shift: int = 6) -> float:
    """Best correlation of vessel maps over shifts up to max_shift px.

    About 0.05 for different eyes, above 0.5 for the same photo.
    """
    (a, mask_a), (b, mask_b) = _vessels(path_a), _vessels(path_b)
    best = -1.0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            m = mask_a & np.roll(mask_b, (dy, dx), (0, 1))
            x = a[m] - a[m].mean()
            y = np.roll(b, (dy, dx), (0, 1))[m]
            y = y - y.mean()
            best = max(best, float(x @ y / np.sqrt((x @ x) * (y @ y))))
    return best


def find_duplicates(
    stats: pd.DataFrame, image_dir: Path = TRAIN_IMAGES_DIR
) -> pd.DataFrame:
    """Pairs of images of different patients that are the same photo.

    stats: rows of load_image_stats for one image folder. Candidates are pairs with
    close hash16, confirmed by vessel_corr. Returns (image_a, image_b, corr),
    image_a belongs to the patient with the smaller ID.
    """
    hashes = np.stack(
        [np.frombuffer(bytes.fromhex(h), np.uint8) for h in stats["hash16"]]
    ).astype(np.float32)
    sq = (hashes**2).sum(axis=1)
    dist = np.sqrt(
        np.maximum(sq[:, None] + sq[None] - 2 * hashes @ hashes.T, 0) / hashes.shape[1]
    )
    pid = stats["patient_id"].to_numpy()
    a, b = np.nonzero(np.triu(dist < MAX_HASH_DIST, 1) & (pid[:, None] != pid[None]))
    a, b = np.where(pid[a] < pid[b], a, b), np.where(pid[a] < pid[b], b, a)
    pairs = pd.DataFrame(
        {
            "image_a": stats["image"].to_numpy()[a],
            "image_b": stats["image"].to_numpy()[b],
        }
    )
    with ThreadPoolExecutor(8) as pool:
        pairs["corr"] = list(
            pool.map(
                lambda p: vessel_corr(image_dir / p[0], image_dir / p[1]),
                zip(pairs["image_a"], pairs["image_b"]),
            )
        )
    return pairs[pairs["corr"] > MIN_VESSEL_CORR].reset_index(drop=True)


def _patient_id(image: str) -> int:
    """Patient ID from a file name like 123_left.jpg."""
    return int(image.split("_")[0])


def bad_eyes(eyes: pd.DataFrame, duplicates: pd.DataFrame) -> pd.DataFrame:
    """Eyes to drop and why: (image, reason), in the order of ``eyes``.

    eyes: output of load_eyes; duplicates: output of find_duplicates. An eye with
    several reasons gets them joined with "+".
    """
    by_image = eyes.set_index("image")
    images_of = eyes.groupby("patient_id")["image"].agg(list)
    compared = ["age", "sex", *(f"eye_{label}" for label in LABELS)]
    rows = [(image, "unreadable") for image in eyes.loc[is_unreadable(eyes), "image"]]
    for a, b in zip(duplicates["image_a"], duplicates["image_b"]):
        if (by_image.loc[a, compared] == by_image.loc[b, compared]).all():
            rows.append((b, "duplicate"))
        else:
            for patient in (_patient_id(a), _patient_id(b)):
                rows += [(image, "conflicting_copy") for image in images_of[patient]]
    bad = pd.DataFrame(rows, columns=["image", "reason"])
    bad = bad.groupby("image")["reason"].agg(lambda r: "+".join(sorted(set(r))))
    order = eyes["image"][eyes["image"].isin(bad.index)]
    return bad.loc[order].reset_index()


def drop_bad_eyes(eyes: pd.DataFrame, duplicates: pd.DataFrame) -> pd.DataFrame:
    """load_eyes output without ``bad_eyes``, patient labels rebuilt from the rest.

    A patient left without eyes disappears.
    """
    bad = bad_eyes(eyes, duplicates)
    kept = eyes[~eyes["image"].isin(bad["image"])].reset_index(drop=True)
    return recompute_patient_labels(kept)


def duplicate_groups(eyes: pd.DataFrame, duplicates: pd.DataFrame) -> pd.Series:
    """Group of each patient in ``eyes``: patients linked by a shared photo share one.

    Returns a Series indexed by patient_id (sorted), value = smallest patient_id of the
    group. Pass it to make_patient_split so linked patients land in one split.
    """
    parent = {int(p): int(p) for p in eyes["patient_id"].unique()}

    def root(p: int) -> int:
        while parent[p] != p:
            p = parent[p]
        return p

    for a, b in zip(duplicates["image_a"], duplicates["image_b"]):
        pa, pb = _patient_id(a), _patient_id(b)
        if pa in parent and pb in parent:
            ra, rb = root(pa), root(pb)
            parent[max(ra, rb)] = min(ra, rb)
    return pd.Series({p: root(p) for p in sorted(parent)}, name="group").rename_axis(
        "patient_id"
    )
