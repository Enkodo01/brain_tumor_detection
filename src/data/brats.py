"""BraTS-GLI 2023 segmentation dataset (adult glioma).

BraTS 2023 reorganized the challenge into sub-cohorts (GLI, MEN, MET, PED, SSA)
and changed the label scheme from {0, 1, 2, 4} (2020-2021) to {0, 1, 2, 3}:

* 0 - background
* 1 - necrotic tumor core (NCR)
* 2 - peritumoral edematous/invaded tissue (ED)
* 3 - GD-enhancing tumor (ET)

Per the BraTS challenge spec, models are evaluated on three nested regions:

* WT (whole tumor)        = NCR | ED | ET  = {1, 2, 3}
* TC (tumor core)         = NCR | ET       = {1, 3}
* ET (enhancing tumor)    = ET             = {3}

The label conversion happens in :func:`labels_to_brats_regions` and is unit tested.

The on-disk layout is::

    <root>/
      BraTS-GLI-<id>-<timepoint>/
        BraTS-GLI-<id>-<timepoint>-t1n.nii.gz
        BraTS-GLI-<id>-<timepoint>-t1c.nii.gz
        BraTS-GLI-<id>-<timepoint>-t2w.nii.gz
        BraTS-GLI-<id>-<timepoint>-t2f.nii.gz
        BraTS-GLI-<id>-<timepoint>-seg.nii.gz

Modality codes changed from 2021 (`t1` → `t1n`, `t1ce` → `t1c`, `t2` → `t2w`,
`flair` → `t2f`) and the file-name separator between case ID and modality is
now a dash (was an underscore).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REGION_NAMES: tuple[str, ...] = ("WT", "TC", "ET")
N_REGIONS: int = len(REGION_NAMES)

# Modality channels stacked in this fixed order. Hard-coded; load-time assert ensures
# all four exist for every case. Codes are the BraTS 2023 short names:
# t1n = native T1, t1c = post-contrast T1, t2w = T2-weighted, t2f = T2-FLAIR.
MODALITIES: tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
N_MODALITIES: int = len(MODALITIES)

# Raw BraTS-2023 label values present in the segmentation NIfTI. The 2020-2021 challenges
# used 4 instead of 3 for enhancing tumor.
BRATS_RAW_LABELS: tuple[int, ...] = (0, 1, 2, 3)


def labels_to_brats_regions(seg: torch.Tensor) -> torch.Tensor:
    """Convert raw BraTS-2023 labels {0,1,2,3} into a 3-channel binary mask (WT, TC, ET).

    Args:
        seg: integer-valued tensor with raw BraTS labels. Any shape with arbitrary
            leading dims is supported; the region channel is prepended.

    Returns:
        Float tensor of shape ``(3, *seg.shape)`` with values in {0., 1.}.
        Channel order: WT, TC, ET.
    """
    if seg.dtype.is_floating_point:
        seg = seg.round().to(torch.int64)
    wt = (seg == 1) | (seg == 2) | (seg == 3)
    tc = (seg == 1) | (seg == 3)
    et = seg == 3
    return torch.stack([wt, tc, et], dim=0).float()


@dataclass(frozen=True)
class BraTSCase:
    """A single BraTS subject, identified by directory name (e.g. ``BraTS-GLI-00000-000``)."""

    case_id: str
    modality_paths: dict[str, Path]
    seg_path: Path | None


def discover_brats_cases(root: str | Path) -> list[BraTSCase]:
    """Scan a BraTS-GLI 2023 root directory for valid cases.

    Each subdirectory ``<root>/<case_id>/`` is expected to contain at minimum
    ``<case_id>-{t1n,t1c,t2w,t2f}.nii.gz`` (note the dash separator - BraTS 2023
    switched from underscore). The segmentation file ``<case_id>-seg.nii.gz`` is
    optional (test cases lack labels).

    Cases missing any required modality are skipped with a warning printed to stderr.
    """
    import sys

    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"BraTS root not found: {root}")

    cases: list[BraTSCase] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        case_id = entry.name
        modality_paths: dict[str, Path] = {}
        ok = True
        for mod in MODALITIES:
            candidate = entry / f"{case_id}-{mod}.nii.gz"
            if not candidate.is_file():
                print(f"[brats] skipping {case_id}: missing {candidate.name}", file=sys.stderr)
                ok = False
                break
            modality_paths[mod] = candidate
        if not ok:
            continue
        seg = entry / f"{case_id}-seg.nii.gz"
        cases.append(
            BraTSCase(
                case_id=case_id,
                modality_paths=modality_paths,
                seg_path=seg if seg.is_file() else None,
            )
        )
    return cases


def discover_precomputed_records(root: str | Path) -> list[dict[str, object]]:
    """Discover precomputed .npy case pairs written by ``scripts/preprocess_brats.py``.

    Expects ``<root>/<case_id>_image.npy`` and ``<root>/<case_id>_label.npy``. Returns
    MONAI records carrying the .npy paths as strings (loaded lazily by the transform).
    Sorted by case_id so the seeded train/val split matches the NIfTI path exactly.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Precomputed BraTS root not found: {root}")
    records: list[dict[str, object]] = []
    suffix = "_image.npy"
    for img in sorted(root.glob(f"*{suffix}")):
        case_id = img.name[: -len(suffix)]
        lbl = root / f"{case_id}_label.npy"
        if lbl.is_file():
            records.append({"case_id": case_id, "image": str(img), "label": str(lbl)})
    return records


def case_to_monai_record(case: BraTSCase) -> dict[str, object]:
    """Convert a :class:`BraTSCase` to a dict consumable by MONAI dictionary transforms.

    MONAI's standard idiom uses ``image`` (list of modality paths, channel-first after
    ``LoadImaged + EnsureChannelFirstd + ConcatItemsd``) and ``label`` keys.
    """
    record: dict[str, object] = {
        "case_id": case.case_id,
        # Order is fixed by MODALITIES.
        "image": [str(case.modality_paths[m]) for m in MODALITIES],
    }
    if case.seg_path is not None:
        record["label"] = str(case.seg_path)
    return record


def build_monai_dicts(
    cases: Sequence[BraTSCase], require_labels: bool = True
) -> list[dict[str, object]]:
    """Build a list of MONAI records, optionally requiring all cases to have segmentations."""
    out: list[dict[str, object]] = []
    for c in cases:
        if require_labels and c.seg_path is None:
            continue
        out.append(case_to_monai_record(c))
    return out


def train_val_split(
    records: list[dict[str, object]], val_fraction: float, seed: int
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Deterministic seed-shuffled split. The same seed yields the same validation cases
    across the 2D and 3D datamodules and the eval scripts, so model comparisons are paired.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(records))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * val_fraction))
    train = [records[i] for i in idx[n_val:]]
    val = [records[i] for i in idx[:n_val]]
    return train, val


def zscore_within_mask(
    volume: np.ndarray | torch.Tensor, eps: float = 1e-6
) -> np.ndarray | torch.Tensor:
    """Per-channel Z-score normalization within the non-zero brain mask.

    BraTS volumes are already skull-stripped, so the non-zero region of any modality is
    the brain. This is critical - naïve global [0,1] rescaling discards intensity
    information across patients and tanks performance.
    """
    is_torch = isinstance(volume, torch.Tensor)
    arr = volume.detach().cpu().numpy() if is_torch else np.asarray(volume)
    out = arr.astype(np.float32, copy=True)
    # First axis is channel.
    for c in range(out.shape[0]):
        ch = out[c]
        mask = ch > 0
        if mask.any():
            m = ch[mask].mean()
            s = ch[mask].std() + eps
            out[c] = np.where(mask, (ch - m) / s, 0.0)
    return torch.from_numpy(out) if is_torch else out
