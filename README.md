# U-Net Lesion Segmentation on Synthetic MRI-like Slices

[![tests](https://github.com/abdullah-bin-masaud/AI-Medical-Image-Segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullah-bin-masaud/AI-Medical-Image-Segmentation/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-green)

A small PyTorch U-Net that segments lesions in **synthetic, procedurally generated** brain-MRI-like images.
**No real patient data is used**, and the model has not been tested on real MRI scans.

![Validation slices: input, ground truth and prediction](visualizations/segmentation_results.png)

## What it does
A segmentation project needs data loading, a network, a loss and the right metrics. This repo builds that
pipeline end to end on generated data, so it runs on a laptop CPU without downloading a dataset:

- `data/synthetic_medical_generator.py` draws 128x128 slices: skull and brain ellipses, two ventricles, a bright
  circular "lesion" in about 85% of slices, and Gaussian noise. The lesion circle is the ground-truth mask.
- `models/unet.py` is a light U-Net (3 down and 3 up levels with skip connections, BatchNorm, sigmoid output).
- `train_evaluate.py` trains with binary cross-entropy and Adam, reports **Dice** and **IoU** on a held-out 20%
  split and saves the figure above.

## Results
One run with `SEED = 42` on CPU (50 slices: 40 train, 10 validation, 200 epochs, about 10 minutes):

| Metric (validation, 10 slices) | Value |
|---|---|
| Mean Dice | 0.987 |
| Mean IoU | 0.975 |

The numbers are high because the task is easy: each lesion is a bright, sharp-edged circle. They show that the
pipeline works, not how it would do on real MRI. With the original 15 epochs the model predicted empty masks
(Dice 0.20, coming only from the 2 lesion-free slices), so training was raised to 200 epochs.

## Quick start
```bash
pip install -r requirements.txt
python train_evaluate.py       # generates data, trains, prints Dice and IoU, writes visualizations/
pytest -q                      # 3 tests: metrics and U-Net output shape
```

## Project structure
```
data/synthetic_medical_generator.py   synthetic slices and masks (.npy files are not committed)
models/unet.py                        U-Net
evaluate.py                           Dice and IoU
train_evaluate.py                     training, validation and the figure
tests/                                unit tests, run in CI
```

## Tech
Python, PyTorch, NumPy, OpenCV (to draw the synthetic data), Matplotlib, pytest, GitHub Actions.

## Limitations
- Synthetic data only; real MRI has varied anatomy, intensities and lesion shapes.
- 50 slices and a single 40/10 split, so the validation set is very small.
- Full-batch training without augmentation or early stopping.
- Next step: train and evaluate on a public dataset such as BraTS, with a Dice loss.

## License
MIT
