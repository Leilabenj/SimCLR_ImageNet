# SimCLR Self-Supervised Learning on ImageNet

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A PyTorch implementation of SimCLR (Simple Contrastive Learning of Representations) for self-supervised learning on ImageNet-1k. This project was completed as part of **CS-461: Foundation Models and Generative AI** at EPFL.

## Overview

This project implements a self-supervised learning framework using contrastive learning principles. The model learns visual representations by maximizing agreement between differently augmented views of the same image, without requiring labeled data.

### Key Features

- **SimCLR-style contrastive learning** with InfoNCE loss
- **ResNet-34 encoder** with modified architecture for 64×64 images
- **Strong data augmentation** pipeline (random crop, color jitter, blur, solarization)
- **Three-layer projection head** (1000 → 2048 → 2048 → 128)
- **Comprehensive evaluation** with k-NN and linear probes
- **Out-of-distribution (OOD) generalization** assessment

## Results

### Final Model Performance

| Model | Train Loss | Val Loss | kNN Acc (Train) | Linear Probe (Train) | kNN Acc (OOD) | Linear Probe (OOD) |
|:-----:|:----------:|:--------:|:---------------:|:-------------------:|:-------------:|:-------------------:|
| **Baseline** (50 epochs) | 3.88 | 4.07 | 17.72% | 23.20% | 12.25% | 16.50% |
| **ResNet-34** (200 epochs) | 0.28 | 0.61 | 36.04% | 34.00% | 23.00% | 28.50% |
| **ResNet-34** (300 epochs) | 0.26 | 0.61 | 37.00% | 35.00% | 23.35% | 28.30% |
| **ResNet-34** (400 epochs) 🏆 | **0.16** | **0.45** | **37.00%** | **35.00%** | **23.75%** | **29.20%** |

### Key Improvements

- **~2x improvement** in k-NN accuracy compared to baseline (17.72% → 37.00%)
- **~1.8x improvement** in linear probe accuracy (23.20% → 35.00%)
- **Strong OOD generalization** with 29.20% linear probe accuracy on unseen classes

### Training Progress

![Training Loss Curves](images/training_loss_curves.png)
*Training and validation loss curves showing smooth convergence over 400 epochs*

![Combined Training Metrics](images/combined_training_metrics.png)
*Complete training progress: training loss (log scale), validation loss, and k-NN probe accuracy for the final ResNet-34 model*

![k-NN Accuracy Comparison](images/knn_accuracy_curves.png)
*k-NN probe accuracy comparison across different model configurations. Note the evaluation anomaly at epoch 300 when TauScheduler was introduced.*

## Architecture

### Model Components

1. **Encoder**: ResNet-34 with modifications:
   - 3×3 stem (stride=1, padding=1) instead of 7×7
   - No max-pooling layer (preserves spatial detail for 64×64 images)
   - Classification head replaced to output 1000-dimensional features

2. **Projection Head**: 3-layer MLP
   - Input: 1000-dim encoder features
   - Hidden: 2048-dim → 2048-dim (BatchNorm + ReLU)
   - Output: 128-dim normalized embeddings

### Data Augmentation

The augmentation pipeline includes:
- Random resized crop (scale: 0.25-1.0, ratio: 0.75-1.33)
- Random horizontal flip (p=0.5)
- Random color jitter (brightness, contrast, saturation: 0.8, hue: 0.2)
- Random grayscale conversion (p=0.2)
- Random Gaussian blur (p=0.5, kernel_size=9)
- Random solarization (p=0.2, threshold=128)
- ImageNet normalization

![Augmentation Examples](images/augmentation_examples.png)
*Example of SimCLR data augmentation: original images and their augmented views*

![Multiple Augmentations](images/multiple_augmentations.png)
*Multiple augmented views of the same image demonstrating the augmentation diversity*

## Project Structure

```
cs461_assignment1/
├── README.md                    # This file
├── models.py                    # Model architectures (ImageEncoder, SimCLRBaseline, SimCLRResnet34)
├── utils.py                     # Training utilities, data loaders, evaluation functions
├── eval.py                      # Model evaluation script
├── workflow.ipynb               # Main training notebook
├── report.md                    # Detailed technical report
├── requirements.txt             # Python dependencies
├── visualizations.ipynb         # Visualization notebook
├── checkpoints/                 # Model checkpoints
│   ├── final_model_resnet34.safetensors
│   └── ...
├── logs/                        # Training logs
│   └── training_log_resnet34_400ep.csv
├── images/                      # Generated visualizations
│   ├── training_loss_curves.png
│   ├── knn_accuracy_curves.png
│   ├── augmentation_examples.png
│   └── ...
└── cs461_assignment1_data/      # Dataset (not included in repo)
    ├── train.npz
    ├── val.npz
    └── ood.npz
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/cs461_assignment1.git
cd cs461_assignment1

# Install dependencies
pip install -r requirements.txt
```

### Training

The main training pipeline is in `workflow.ipynb`. Key hyperparameters:

- **Batch size**: 256
- **Learning rate**: 1e-3 (AdamW optimizer)
- **Weight decay**: 1e-4
- **Scheduler**: Cosine annealing with warmup (10% of total epochs)
- **Temperature (τ)**: 0.1 (with cosine schedule 0.12→0.08 from epoch 300)
- **Epochs**: 400

### Evaluation

```bash
# Evaluate your trained model
python eval.py --submission-folder ./checkpoints --data-dir ./cs461_assignment1_data
```

## Technical Highlights

### Contrastive Loss (InfoNCE)

The model uses NT-Xent (Normalized Temperature-scaled Cross Entropy) loss:

```python
def nt_xent(z1, z2, tau=0.1):
    # z1, z2: normalized embeddings from two augmented views
    # Maximizes similarity between positive pairs, minimizes similarity to negatives
    # Temperature τ controls the sharpness of the distribution
```

### Training Strategy

- **Extended training**: 400 epochs (vs 50 baseline) for better convergence
- **Temperature scheduling**: Cosine schedule from τ=0.12→0.08 during extended training
- **Checkpointing**: Full state saved every epoch for reproducibility
- **Evaluation**: k-NN and linear probes every 5 epochs

### Design Choices

1. **ResNet-34 over ResNet-18**: Better representational capacity while maintaining batch size of 256
2. **ResNet-34 over ResNet-50**: Avoided reducing batch size (critical for contrastive learning)
3. **3-layer projection**: Deeper projections improve contrastive alignment (SimCLR principle)
4. **Strong augmentations**: Adapted from SimCLR v2 for 64×64 images

## Visualizations

Comprehensive visualizations are available in `visualizations.ipynb`. All visualizations are saved to the `images/` directory.

### Dataset Samples

![Training Samples](images/training_samples.png)
*Sample images from the training dataset (200 classes, 100k images)*

![Validation Samples](images/validation_samples.png)
*Sample images from the validation dataset (200 classes, 10k images)*

![OOD Samples](images/ood_samples.png)
*Sample images from the out-of-distribution dataset (200 unseen classes, 10k images)*

### Performance Comparisons

![Performance Comparison](images/performance_comparison.png)
*Bar charts comparing k-NN and linear probe accuracies across all model configurations*

![Training vs OOD](images/train_vs_ood.png)
*Comparison of linear probe accuracy on training set vs. OOD set, demonstrating generalization capability*

### Dataset Statistics

![Dataset Statistics](images/dataset_statistics.png)
*Class distribution histograms for training, validation, and OOD datasets*

**Key Observations:**
- Smooth convergence over 400 epochs
- Stable validation loss
- Consistent improvements in OOD generalization
- Note: Evaluation anomaly observed at epoch 300-305 when TauScheduler was introduced (see report for details)

## Report

See `report.md` for detailed discussion of:
- Implementation choices and justifications
- Data augmentation strategy
- Model architecture decisions
- Training procedure and hyperparameters
- Results analysis and OOD generalization

## Dependencies

- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- scikit-learn
- safetensors
- tqdm
- matplotlib (for visualizations)
- pandas (for log analysis)

See `requirements.txt` for exact versions.

## References

- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709). ICML 2020.
- Chen, T., et al. (2020). [Big Self-Supervised Models are Strong Semi-Supervised Learners](https://arxiv.org/abs/2006.10029). NeurIPS 2020.


## License

This project is part of an academic assignment. Please respect the academic integrity policies of EPFL.

## Acknowledgments

- EPFL CS-461 course staff for the assignment framework
- SimCLR authors for the foundational methodology

