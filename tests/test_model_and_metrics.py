import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import dice_coefficient, iou_score  # noqa: E402
from models.unet import UNet  # noqa: E402


def test_perfect_overlap_scores_one():
    mask = np.zeros((8, 8))
    mask[2:5, 2:5] = 1
    assert dice_coefficient(mask, mask) == 1.0
    assert iou_score(mask, mask) == 1.0


def test_no_overlap_scores_near_zero():
    a = np.zeros((8, 8))
    b = np.zeros((8, 8))
    a[0:2, 0:2] = 1
    b[6:8, 6:8] = 1
    assert dice_coefficient(a, b) < 1e-3
    assert iou_score(a, b) < 1e-3


def test_unet_output_matches_input_shape_and_is_probability():
    model = UNet(in_channels=1, num_classes=1).eval()
    with torch.no_grad():
        out = model(torch.rand(2, 1, 128, 128))
    assert out.shape == (2, 1, 128, 128)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
