"""Precompute BraTS-GLI cases to uncompressed .npy for fast training I/O.

Runs the deterministic prefix of the training pipeline once per case (load →
channel-first → concat modalities → crop to brain bbox → z-score normalize) and
writes, per case:

    <out>/<case_id>_image.npy   float16, shape (4, H, W, D)
    <out>/<case_id>_label.npy   uint8,   shape (1, H, W, D), raw labels {0,1,2,3}

Training then only applies the random transforms, so gzip decompression + NIfTI
parsing + normalization are paid once here instead of every epoch. The foreground
crop roughly halves both on-disk size and per-batch work.

Usage:
    python scripts/preprocess_brats.py --in data/brats2023_gli --out data/brats2023_gli_npy
    python scripts/preprocess_brats.py --in ... --out ... --limit 10   # quick check
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Single-threaded BLAS per worker. Each worker runs NumPy/MONAI ops whose BLAS spawns
# one thread per core by default; with N workers that is N*ncores threads thrashing the
# CPU (huge context-switch overhead, ~no useful work). Must be set before numpy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.brats import build_monai_dicts, discover_brats_cases  # noqa: E402
from src.data.brats_transforms import precompute_transforms  # noqa: E402

_TX = None


def _init_worker() -> None:
    global _TX
    import torch

    torch.set_num_threads(1)
    _TX = precompute_transforms()


def _process_one(record: dict, out_dir: str) -> str:
    global _TX
    assert _TX is not None
    case_id = str(record["case_id"])
    img_path = Path(out_dir) / f"{case_id}_image.npy"
    lbl_path = Path(out_dir) / f"{case_id}_label.npy"
    if img_path.exists() and lbl_path.exists():
        return f"skip {case_id}"
    d = _TX(record)
    image = np.asarray(d["image"]).astype(np.float16)  # (4, H, W, D)
    label = np.asarray(d["label"]).astype(np.uint8)  # (1, H, W, D)
    assert image.ndim == 4 and image.shape[0] == 4, f"{case_id} image {image.shape}"
    assert label.ndim == 4 and label.shape[0] == 1, f"{case_id} label {label.shape}"
    assert image.shape[1:] == label.shape[1:], f"{case_id} mismatch {image.shape} {label.shape}"
    # Atomic-ish write: save to tmp then rename, so an interrupted run leaves no half
    # files. tmp names must end in .npy or np.save appends a second .npy extension.
    img_tmp = Path(out_dir) / f"{case_id}_image.tmp.npy"
    lbl_tmp = Path(out_dir) / f"{case_id}_label.tmp.npy"
    np.save(img_tmp, image)
    np.save(lbl_tmp, label)
    img_tmp.rename(img_path)
    lbl_tmp.rename(lbl_path)
    return f"ok {case_id} {tuple(image.shape)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = discover_brats_cases(args.inp)
    records = build_monai_dicts(cases, require_labels=True)
    if args.limit:
        records = records[: args.limit]
    print(f"[preprocess] {len(records)} labelled cases -> {out_dir} ({args.workers} workers)")

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(_process_one, r, str(out_dir)): r["case_id"] for r in records}
        for fut in as_completed(futs):
            msg = fut.result()
            done += 1
            if done % 50 == 0 or done == len(records) or msg.startswith("ok") and done <= 3:
                print(f"[preprocess] {done}/{len(records)} {msg}", flush=True)
    print("[preprocess] done")


if __name__ == "__main__":
    main()
