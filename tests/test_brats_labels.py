"""Unit-test the BraTS label conversion. Getting this wrong silently invalidates Dice."""

from __future__ import annotations

import torch

from src.data.brats import BRATS_RAW_LABELS, labels_to_brats_regions


def test_raw_label_set_has_no_three() -> None:
    assert 3 not in BRATS_RAW_LABELS
    assert set(BRATS_RAW_LABELS) == {0, 1, 2, 4}


def test_region_mapping_matches_spec(brats_label_tensor: torch.Tensor) -> None:
    regions = labels_to_brats_regions(brats_label_tensor)
    # Output shape: (3, H, W) since the input is (H, W). Channel order WT, TC, ET.
    assert regions.shape == (3, *brats_label_tensor.shape)
    wt, tc, et = regions[0], regions[1], regions[2]

    # WT = {1, 2, 4}
    expected_wt = torch.isin(brats_label_tensor, torch.tensor([1, 2, 4])).float()
    assert torch.equal(wt, expected_wt)

    # TC = {1, 4}
    expected_tc = torch.isin(brats_label_tensor, torch.tensor([1, 4])).float()
    assert torch.equal(tc, expected_tc)

    # ET = {4}
    expected_et = (brats_label_tensor == 4).float()
    assert torch.equal(et, expected_et)


def test_region_mapping_nesting() -> None:
    """ET ⊆ TC ⊆ WT must hold voxel-wise."""
    label = torch.tensor([0, 1, 2, 4, 4, 2, 1, 0])
    regions = labels_to_brats_regions(label)
    wt, tc, et = regions[0], regions[1], regions[2]
    assert torch.all(et <= tc)
    assert torch.all(tc <= wt)


def test_region_mapping_floating_input() -> None:
    """Some MONAI pipelines emit float label tensors. The conversion must still work."""
    label = torch.tensor([0.0, 1.0, 2.0, 4.0])
    regions = labels_to_brats_regions(label)
    assert regions.shape == (3, 4)
    assert torch.equal(regions[2], torch.tensor([0.0, 0.0, 0.0, 1.0]))
