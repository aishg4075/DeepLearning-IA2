# Solar Panel Defect Classification using Deep Learning

**Internal Assessment 2 — Deep Learning (216U42C601)**  
KJ Somaiya School of Engineering | AI & DS / IT | TY Semester VI

## Problem Statement

Solar panels degrade in efficiency when dust, snow, bird droppings, or physical/electrical damage accumulates on their surface. This project builds a deep learning classifier that automatically detects the type of defect from an image.

## Dataset

- **Source:** [Kaggle — Solar Panel Images](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images)
- **Classes:** Clean, Dusty, Bird-drop, Electrical-damage, Physical-Damage, Snow-Covered (6 classes)
- **Total:** 869 images
- **Imbalance:** 2.8x (Physical-Damage: 69 vs Clean: 193)

## Architecture

**EfficientNetB4** (Transfer Learning, ImageNet Pre-trained)

```
Input (380×380×3)
  → preprocess_input (EfficientNet normalization)
  → EfficientNetB4 (FROZEN, 19M params)
  → GlobalAveragePooling2D (1792-d)
  → Dense(128, ReLU, L2=1e-4)
  → Dropout(0.3)
  → Dense(6, Softmax)
```

- **Trainable:** 230K params (head only)
- **Frozen:** 17.7M params (ImageNet backbone)

## Results

| Metric | Score |
|--------|-------|
| **Validation Accuracy** | **89.47%** |
| Macro Precision | 89.58% |
| Macro Recall | 90.22% |
| Macro F1-Score | 89.75% |

### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Bird-drop | 0.84 | 0.82 | 0.83 |
| Clean | 0.90 | 0.95 | 0.92 |
| Dusty | 0.92 | 0.87 | 0.89 |
| Electrical-damage | 1.00 | 0.90 | 0.95 |
| Physical-Damage | 0.80 | 0.92 | 0.86 |
| Snow-Covered | 0.92 | 0.96 | 0.94 |

## Key Design Decisions

| Decision | Reasoning |
|----------|-----------|
| Frozen backbone | Fine-tuning always caused overfitting on ~700 training images |
| `preprocess_input` | `rescale=1/255` double-normalizes and gives 23% accuracy |
| `class_weight='balanced'` | Handles 2.8x imbalance without oversampling |
| No CLAHE | Distorts pretrained feature distributions (tested, hurt accuracy) |
| No TTA | Augmentation at inference added noise (tested, hurt accuracy) |
| No vertical flip | Solar panels are never upside-down |
| Label smoothing 0.1 | Reduces overconfidence on small dataset |

## Experiment History

| Run | Model | Key Change | Val Accuracy |
|-----|-------|------------|-------------|
| 1 | EfficientNetB0 | rescale=1/255 (wrong) | 23% |
| 2 | EfficientNetB0 | preprocess_input + fine-tune | 86% |
| 3 | EfficientNetB0 | 3-phase fine-tune + TTA | 85% |
| 4 | MobileNetV2 | Full unfreeze | 79% |
| 5 | EfficientNetB3 | Frozen + minimal head | 90.6% |
| 6 | EfficientNetB3 | Dense(128) + light fine-tune | 91.2% |
| 7 | DenseNet121+B3 | CLAHE + ensemble | 85.4% |
| **Final** | **EfficientNetB4** | **Frozen + 380×380 + class_weight** | **89.5%** |

## Comparison with Published Research

| Paper | Model | Accuracy |
|-------|-------|----------|
| Jaybhaye et al. (Springer, 2024) | DenseNet121 | 93.75% |
| Ledmaoui et al. (PMC, 2024) | VGG16 | 91.46% |
| **Ours** | **EfficientNetB4** | **89.47%** |

## How to Run

1. Open `16014223007_16014223030_DL_IA2.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run all cells — dataset downloads automatically via `opendatasets` (requires Kaggle API credentials)

## Requirements

- Python 3.10+
- TensorFlow 2.19+
- Google Colab (free tier, T4 GPU)

## Team

| Name | Roll No |
|------|---------|
| Aishwarya Gawali | 16014223007 |
| Deon Menezes | 16014223030 |
