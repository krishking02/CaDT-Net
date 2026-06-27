# CaDT-Net: Cascaded Deformable Transformer for Breast Cancer Classification

[![Paper](https://img.shields.io/badge/ICONIP%202024-Published-blue)]()
[![Accuracy](https://img.shields.io/badge/Accuracy-97.79%25-brightgreen)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)]()

> Published at **ICONIP 2024** — International Conference on Neural Information Processing

## Overview

CaDT-Net combines **Cascaded Deformable Convolutions** with **Transformer attention** for breast cancer classification from histopathological images, achieving **97.79% validation accuracy** on the BreakHis dataset.

## Results

| Model | Accuracy |
|-------|----------|
| ResNet-50 | 94.2% |
| EfficientNet-B3 | 96.8% |
| ViT-B/16 | 97.1% |
| **CaDT-Net (Ours)** | **97.79%** |

## Dataset

[BreakHis](https://www.kaggle.com/datasets/ambarish/breakhis) — 7,909 histopathological images, 2 classes (Benign / Malignant)

## Training

```bash
pip install -r requirements.txt
python src/train.py --data_dir data/breast_cancer --epochs 30
```

## Visualizations

![Training Curves](results/cadtnet_curves.png)
![Confusion Matrix](results/cadtnet_cm.png)

## Citation

```bibtex
@inproceedings{gobbilla2024cadtnet,
  title={CaDT-Net: Cascaded Deformable Transformer for Breast Cancer Classification},
  author={Gobbilla, Jaya Krishna},
  booktitle={ICONIP},
  year={2024}
}
```
