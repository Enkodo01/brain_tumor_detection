"""BraTS 2021 segmentation dataset.

BraTS 2021 ships with labels {0, 1, 2, 4}:

* 0 — background
* 1 — necrotic tumor core (NCR)
* 2 — peritumoral edematous/invaded tissue (ED)
* 4 — GD-enhancing tumor (ET)

Per the BraTS challenge spec, models are evaluated on three nested regions:

* WT (whole tumor)        = NCR | ED | ET  = {1, 2, 4}
* TC (tumor core)         = NCR | ET       = {1, 4}
* ET (enhancing tumor)    = ET             = {4}

The label conversion happens in :func:`labels_to_brats_regions` and is unit tested.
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
# all four exist for every case.
MODALITIES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
N_MODALITIES: int = len(MODALITIES)

# Raw BraTS label values present in the segmentation NIfTI. There is intentionally no 3.
BRATS_RAW_LABELS: tuple[int, ...] = (0, 1, 2, 4)


def labels_to_brats_regions(seg: torch.Tensor) -> torch.Tensor:
    """Convert raw BraTS labels {0,1,2,4} into a 3-channel binary mask (WT, TC, ET).

    Args:
        seg: integer-valued tensor with raw BraTS labels. Any shape with arbitrary
            leading dims is supported; the region channel is prepended.

    Returns:
        Float tensor of shape ``(3, *seg.shape)`` with values in {0., 1.}.
        Channel order: WT, TC, ET.
    """
    if seg.dtype.is_floating_point:
        seg = seg.round().to(torch.int64)
    wt = (seg == 1) | (seg == 2) | (seg == 4)
    tc = (seg == 1) | (seg == 4)
    et = seg == 4
    return torch.stack([wt, tc, et], dim=0).float()


@dataclass(frozen=True)
class BraTSCase:
    """A single BraTS subject, identified by directory name (e.g. ``BraTS2021_00000``)."""

    case_id: str
    modality_paths: dict[str, Path]
    seg_path: Path | None


def discover_brats_cases(root: str | Path) -> list[BraTSCase]:
    """Scan a BraTS 2021 root directory for valid cases.

    Each subdirectory ``<root>/<case_id>/`` is expected to contain at minimum
    ``<case_id>_{t1,t1ce,t2,flair}.nii.gz``. The segmentation file
    ``<case_id>_seg.nii.gz`` is optional (test cases lack labels).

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
            candidate = entry / f"{case_id}_{mod}.nii.gz"
            if not candidate.is_file():
                print(f"[brats] skipping {case_id}: missing {candidate.name}", file=sys.stderr)
                ok = False
                break
            modality_paths[mod] = candidate
        if not ok:
            continue
        seg = entry / f"{case_id}_seg.nii.gz"
        cases.append(
            BraTSCase(
                case_id=case_id,
                modality_paths=modality_paths,
                seg_path=seg if seg.is_file() else None,
            )
        )
    return cases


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


def zscore_within_mask(
    volume: np.ndarray | torch.Tensor, eps: float = 1e-6
) -> np.ndarray | torch.Tensor:
    """Per-channel Z-score normalization within the non-zero brain mask.

    BraTS volumes are already skull-stripped, so the non-zero region of any modality is
    the brain. This is critical — naïve global [0,1] rescaling discards intensity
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
