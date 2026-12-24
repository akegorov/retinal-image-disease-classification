"""Screen ODIR-5K for the cyan timestamp pattern seen in the EDA.

Run with the project's Python environment: python scripts/audit_image_text.py
Outputs are written to the ignored outputs/image_text_audit directory. The CSV
contains candidates for visual review. This color filter is not a general OCR.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.images import fundus_mask, load_image, pad_to_square, to_canonical
from src.data.labels import load_eyes
from src.utils.paths import PROJECT_ROOT, SPLITS_DIR, TEST_IMAGES_DIR, TRAIN_IMAGES_DIR


def cyan_pixels(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, (72, 65, 95), (105, 255, 255))


def inspect_image(item: tuple[str, Path]) -> tuple[dict, list[dict]]:
    image_set, path = item
    rgb = load_image(path)
    h, w = rgb.shape[:2]
    depth = max(1, round(h * 0.05))
    band_starts = (0, h - depth)
    candidates = []
    for band_y in band_starts:
        mask = cyan_pixels(rgb[band_y : band_y + depth])
        # Bridge gaps between characters while requiring a horizontal text-like line.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(3, round(w * 0.014)), 3)
        )
        joined = cv2.dilate(mask, kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
        for x, y, bw, bh, _ in stats[1:count]:
            if bw < max(25, 0.03 * w) or bh < 5 or bw < 3 * bh:
                continue
            pixels = int(np.count_nonzero(mask[y : y + bh, x : x + bw]))
            if pixels < max(30, w * 0.05):
                continue
            candidates.append(
                {
                    "image_set": image_set,
                    "image": path.name,
                    "x": int(x),
                    "y": int(y + band_y),
                    "w": int(bw),
                    "h": int(bh),
                    "cyan_pixels": pixels,
                }
            )
    return {
        "image_set": image_set,
        "image": path.name,
        "width": w,
        "height": h,
    }, candidates


def review_images(candidates: pd.DataFrame, output: Path) -> None:
    """Store local review strips beside the CSV, plus each candidate's 224 px input."""
    review = output / "review"
    review.mkdir(exist_ok=True)
    folders = {"training": TRAIN_IMAGES_DIR, "testing": TEST_IMAGES_DIR}
    for n, row in enumerate(candidates.itertuples(index=False), 1):
        rgb = load_image(folders[row.image_set] / row.image)
        y1 = max(0, row.y - 12)
        y2 = min(rgb.shape[0], row.y + row.h + 12)
        x1 = max(0, row.x - 20)
        x2 = min(rgb.shape[1], row.x + row.w + 20)
        strip = rgb[y1:y2, x1:x2]
        cv2.imencode(".png", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))[1].tofile(
            review / f"{n:04d}_strip.png"
        )
        canonical = to_canonical(rgb, 224)
        cv2.imencode(".png", cv2.cvtColor(canonical, cv2.COLOR_RGB2BGR))[1].tofile(
            review / f"{n:04d}_input.png"
        )


def mask_known_stamp(rgb: np.ndarray, regions: pd.DataFrame) -> np.ndarray:
    """Project cyan strokes in visually confirmed boxes onto the 224 px input."""
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for row in regions.itertuples(index=False):
        patch = np.s_[row.y : row.y + row.h, row.x : row.x + row.w]
        mask[patch] |= cyan_pixels(rgb[patch])
    fundus = fundus_mask(rgb).astype(np.uint8)
    if fundus.any():
        x, y, w, h = cv2.boundingRect(fundus)
        mask = (mask * fundus)[y : y + h, x : x + w]
    projected = cv2.resize(
        pad_to_square(mask), (224, 224), interpolation=cv2.INTER_AREA
    )
    return cv2.dilate((projected > 0).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))


def summarize(output: Path) -> None:
    """Summarize the human review and generate a local masking preview."""
    inventory = pd.read_csv(output / "inventory.csv")
    candidates = pd.read_csv(output / "candidates.csv")
    review = pd.read_csv(PROJECT_ROOT / "reports" / "image_text_review.csv")
    fields = ["image_set", "image", "x", "y", "w", "h"]
    matched = review.merge(candidates[fields], on=fields, validate="1:1")
    if len(matched) != len(review):
        raise ValueError("Some reviewed regions do not match the scan")

    keys = ["image_set", "image"]
    confirmed = review.groupby(keys, as_index=False)["visible_at_224"].any()
    images = inventory.merge(
        confirmed.assign(stamp=True), on=keys, how="left", validate="1:1"
    )
    images[["stamp", "visible_at_224"]] = images[["stamp", "visible_at_224"]].eq(True)
    images["cohort"] = images["split"].fillna("excluded_v2")
    images.loc[images["image_set"].eq("testing"), "cohort"] = "external_testing"
    for name, group in [("cohort", ["cohort"]), ("resolution", ["width", "height"])]:
        table = images.groupby(group).agg(
            total=("image", "size"),
            stamps=("stamp", "sum"),
            visible=("visible_at_224", "sum"),
        )
        table.to_csv(output / f"by_{name}.csv")
        print(table.loc[(table["stamps"] > 0) | (name == "cohort")].to_string())
    train = images.loc[images["cohort"].eq("train")].merge(
        load_eyes()[["image", "eye_C"]], on="image", validate="1:1"
    )
    print(train.groupby("visible_at_224")["eye_C"].agg(["sum", "size"]).to_string())

    preview = output / "mask_preview"
    preview.mkdir(exist_ok=True)
    changes = []
    folders = {"training": TRAIN_IMAGES_DIR, "testing": TEST_IMAGES_DIR}
    for (image_set, image), regions in review.groupby(keys):
        rgb = load_image(folders[image_set] / image)
        before = to_canonical(rgb, 224)
        visible = bool(regions["visible_at_224"].any())
        mask = (
            mask_known_stamp(rgb, regions)
            if visible
            else np.zeros((224, 224), np.uint8)
        )
        after = (
            cv2.inpaint(before, mask, 2, cv2.INPAINT_TELEA) if mask.any() else before
        )
        changed = np.any(before != after, axis=2)
        if np.any(changed & (mask == 0)):
            raise RuntimeError(f"Unexpected change outside the text mask for {image}")
        changes.append(
            {
                "image_set": image_set,
                "image": image,
                "visible_at_224": visible,
                "mask_pixels": int(mask.sum()),
                "changed_pixels": int(changed.sum()),
            }
        )
        if visible:
            comparison = np.concatenate(
                [before, cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2RGB), after], axis=1
            )
            encoded = cv2.imencode(".png", cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))[
                1
            ]
            (preview / f"{image_set}_{Path(image).stem}.png").write_bytes(
                encoded.tobytes()
            )
    pd.DataFrame(changes).to_csv(output / "mask_changes.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "outputs" / "image_text_audit"
    )
    parser.add_argument(
        "--summarize", action="store_true", help="Use the saved scan and human review"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.summarize:
        summarize(args.output)
        return

    items = [
        (name, path)
        for name, folder in [
            ("training", TRAIN_IMAGES_DIR),
            ("testing", TEST_IMAGES_DIR),
        ]
        for path in sorted(folder.glob("*.jpg"))
    ]
    if not items:
        raise FileNotFoundError(f"ODIR-5K images not found at {TRAIN_IMAGES_DIR}")
    inventory, candidates = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (info, boxes) in enumerate(pool.map(inspect_image, items), 1):
            inventory.append(info)
            candidates.extend(boxes)
            if i % 1000 == 0:
                print(
                    f"Scanned {i}/{len(items)}; {len(candidates)} candidate boxes",
                    flush=True,
                )

    images = pd.DataFrame(inventory)
    split = pd.read_csv(SPLITS_DIR / "split_v2.csv")
    split["image"] = split["patient_id"].astype(str) + "_" + split["eye"] + ".jpg"
    split["image_set"] = "training"
    images = images.merge(
        split[["image_set", "image", "split"]], how="left", validate="1:1"
    )
    images.to_csv(args.output / "inventory.csv", index=False)
    columns = ["image_set", "image", "x", "y", "w", "h", "cyan_pixels"]
    found = pd.DataFrame(candidates, columns=columns).merge(images, validate="m:1")
    found.to_csv(args.output / "candidates.csv", index=False)
    review_images(found, args.output)
    print(
        f"Scanned {len(images)} images, saved {len(found)} candidate boxes to {args.output}"
    )


if __name__ == "__main__":
    main()
