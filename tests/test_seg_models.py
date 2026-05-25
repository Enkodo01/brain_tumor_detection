"""Forward-pass / metric tests for the BraTS segmentation models (Phase 2).

These exercise the MONAI-backed code paths and are skipped automatically in
environments without the ``[seg]`` extras installed.
"""

from __future__ import annotations

import math

import pytest
import torch

monai = pytest.importorskip("monai")

from src.models.segmentation.swin_unetr import build_swin_unetr  # noqa: E402
from src.models.segmentation.unet2d import build_unet2d  # noqa: E402
from src.models.segmentation.unet3d import build_unet3d  # noqa: E402


def test_unet2d_forward_shape() -> None:
    model = build_unet2d(in_channels=4, out_channels=3)
    x = torch.randn(2, 4, 128, 128)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 3, 128, 128)


def test_unet3d_forward_shape() -> None:
    # Smaller channels for speed in CI; default Hydra config uses (16,32,64,128,256).
    model = build_unet3d(
        in_channels=4,
        out_channels=3,
        channels=(8, 16, 32, 64),
        strides=(2, 2, 2),
        num_res_units=1,
    )
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 32, 32, 32)


def test_swin_unetr_forward_shape() -> None:
    # Total downsample is 32× (patch embed stride 2 + 4 Swin stages at stride 2). A 32³
    # input collapses the bottleneck to 1³, which breaks InstanceNorm; use 64³ so the
    # bottleneck stays at 2³.
    model = build_swin_unetr(in_channels=4, out_channels=3, feature_size=12)
    model.eval()
    x = torch.randn(1, 4, 64, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 64, 64, 64)


def test_sliding_window_inference_runs_on_synthetic_volume() -> None:
    """Sliding-window inference at val time must accept native-size volumes larger than roi."""
    from monai.inferers import sliding_window_inference

    model = build_unet3d(
        in_channels=4,
        out_channels=3,
        channels=(8, 16, 32, 64),
        strides=(2, 2, 2),
        num_res_units=1,
    )
    model.eval()
    # Native BraTS volumes are 240x240x155; use a smaller stand-in for CI speed.
    x = torch.randn(1, 4, 64, 64, 64)
    with torch.no_grad():
        y = sliding_window_inference(
            inputs=x,
            roi_size=(32, 32, 32),
            sw_batch_size=2,
            predictor=model,
            overlap=0.5,
        )
    assert y.shape == (1, 3, 64, 64, 64)


def test_hd95_metric_zero_on_identical_masks() -> None:
    """HD95 of a mask with itself must be 0 for every region."""
    from monai.metrics import HausdorffDistanceMetric

    hd = HausdorffDistanceMetric(
        include_background=True, reduction="mean_batch", percentile=95.0, directed=False
    )
    pred = torch.zeros(1, 3, 16, 16, 16)
    pred[:, :, 4:12, 4:12, 4:12] = 1
    target = pred.clone()
    hd(y_pred=pred, y=target)
    per_region = hd.aggregate().detach().cpu().tolist()
    assert all(v == 0.0 for v in per_region)


def test_hd95_metric_positive_on_shifted_masks() -> None:
    """A mask shifted by k voxels must yield a positive HD95 close to k."""
    from monai.metrics import HausdorffDistanceMetric

    hd = HausdorffDistanceMetric(
        include_background=True, reduction="mean_batch", percentile=95.0, directed=False
    )
    pred = torch.zeros(1, 1, 32, 32, 32)
    target = torch.zeros(1, 1, 32, 32, 32)
    pred[:, :, 4:12, 4:12, 4:12] = 1
    # Shifted by 4 voxels along the first spatial axis.
    target[:, :, 8:16, 4:12, 4:12] = 1
    hd(y_pred=pred, y=target)
    per_region = hd.aggregate().detach().cpu().tolist()
    assert len(per_region) == 1
    value = per_region[0]
    assert not math.isnan(value)
    # 95th percentile of the symmetric Hausdorff between two unit cubes shifted by 4
    # should be on the order of the shift; bracketing is generous to stay robust to
    # implementation details (Euclidean vs Chamfer, boundary handling, etc.).
    assert 1.0 <= value <= 10.0


def test_segmentation_module_validation_epoch_logs_dice_and_hd95(tmp_path) -> None:
    """End-to-end: a one-epoch fit on a synthetic BraTS-shaped batch must log per-region metrics."""
    import lightning as L
    from torch.utils.data import DataLoader, Dataset

    from src.lit.seg_module import SegmentationModule

    class SynthBraTS(Dataset):
        def __init__(self, n: int = 2, size: int = 32) -> None:
            self.n = n
            self.size = size

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            s = self.size
            image = torch.randn(4, s, s, s)
            label = torch.zeros(1, s, s, s, dtype=torch.long)
            # Plant a small WT+TC+ET region (raw label 3 in the BraTS 2023 scheme) so
            # metrics aren't degenerate.
            label[:, s // 4 : 3 * s // 4, s // 4 : 3 * s // 4, s // 4 : 3 * s // 4] = 3
            return {"image": image, "label": label}

    model = build_unet3d(
        in_channels=4,
        out_channels=3,
        channels=(8, 16, 32, 64),
        strides=(2, 2, 2),
        num_res_units=1,
    )
    module = SegmentationModule(
        model=model,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        roi_size=(16, 16, 16),
        sw_batch_size=2,
        sw_overlap=0.25,
    )
    train_loader = DataLoader(SynthBraTS(n=2, size=32), batch_size=1)
    val_loader = DataLoader(SynthBraTS(n=1, size=32), batch_size=1)
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
        limit_train_batches=1,
        limit_val_batches=1,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    # All three regions + the dice_mean composite must be present.
    metrics = trainer.callback_metrics
    for region in ("WT", "TC", "ET"):
        assert f"val/dice_{region}" in metrics
        assert f"val/hd95_{region}" in metrics
    assert "val/dice_mean" in metrics
