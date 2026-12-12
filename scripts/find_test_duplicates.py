"""Find the Kaggle Testing images that also appear in Training.

The Kaggle set has no patient identifiers, and many Testing images are re-encoded copies of
Training images or neighbouring slices of the same scan. Each image is reduced to a 64x64
grayscale vector with zero mean and unit norm, and every Testing image is matched to the
Training image with the highest correlation. Above 0.97 the pair is the same slice (re-encoded,
resized or with another contrast); between 0.90 and 0.97 it is mostly a neighbouring slice of
the same scan. Example pairs are in assets/dedup/pairs.png.

    python scripts/find_test_duplicates.py --root dataset
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
SUFFIXES = (".jpg", ".jpeg", ".png")


def scan(split_dir: Path) -> list[tuple[Path, str]]:
    """Same order as src.data.kaggle_cls, so row i matches sample i of the test loader."""
    return [
        (p, name)
        for name in CLASSES
        for p in sorted((split_dir / name).iterdir())
        if p.suffix.lower() in SUFFIXES
    ]


def vector(path: Path, size: int = 64) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    a = a.flatten() - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def save_pairs(rows: list[dict], root: Path, out: Path, levels=(1.0, 0.98, 0.95, 0.92)) -> None:
    """One Testing image (left) and its nearest Training image (right) per correlation level."""
    tile, gap, head = 200, 10, 22
    sheet = Image.new("RGB", (2 * tile + gap, len(levels) * (tile + head + gap)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, level in enumerate(levels):
        row = min(rows, key=lambda r: abs(r["correlation"] - level))
        y = k * (tile + head + gap)
        draw.text((4, y + 4), f"correlation {row['correlation']:.3f}", fill="black")
        for col, key in enumerate(("test_image", "nearest_train_image")):
            with Image.open(root / row[key]) as im:
                sheet.paste(im.convert("RGB").resize((tile, tile)), (col * (tile + gap), y + head))
    sheet.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--out", default="assets/dedup/test_duplicates.csv")
    args = ap.parse_args()

    root = Path(args.root)
    train, test = scan(root / "Training"), scan(root / "Testing")
    train_v = np.stack([vector(p) for p, _ in train])
    rows = []
    for i, (path, label) in enumerate(test):
        corr = train_v @ vector(path)
        j = int(corr.argmax())
        rows.append(
            {
                "idx": i,
                "test_image": path.relative_to(root).as_posix(),
                "label": label,
                "nearest_train_image": train[j][0].relative_to(root).as_posix(),
                "nearest_train_label": train[j][1],
                "correlation": round(float(corr[j]), 4),
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_pairs(rows, root, out.with_name("pairs.png"))
    corr = np.array([r["correlation"] for r in rows])
    print(f"{len(rows)} Testing images, written to {out}")
    for t in (0.97, 0.90):
        print(f"  correlation >= {t:.2f}: {(corr >= t).sum()}")


if __name__ == "__main__":
    main()
