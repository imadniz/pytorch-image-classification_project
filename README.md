# PyTorch Image Classification: Building CNNs from Scratch

> **A deep learning project demonstrating PyTorch fundamentals through custom CNN architecture, achieving 79.55% accuracy on CIFAR-10**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

---

## Project Overview

This project showcases my journey from traditional machine learning (4+ years with scikit-learn, XGBoost) into deep learning with PyTorch. Rather than simply using pre-trained models, I built a convolutional neural network from scratch to deeply understand the fundamentals of neural architecture design, training loops, and computer vision.

**Key Achievement:** 79.55% accuracy on CIFAR-10 classification - **exceeding the typical 65-75% range** for custom CNN architectures on this dataset.

### Why This Project Stands Out

- **Built from Scratch**: Custom CNN architecture demonstrating fundamental understanding (not just using pre-trained models)
- **Beginner-Friendly Documentation**: Extensive explanations comparing PyTorch to familiar scikit-learn patterns  
- **Real Problem-Solving**: Overcame GPU compatibility issues, optimized for CPU training
- **Production Thinking**: Made practical trade-offs between model complexity and hardware constraints

---

## Results Summary

| Metric | Value | Comparison |
|--------|-------|------------|
| **Test Accuracy** | **79.55%** | Expected: 65-75% ✓ |
| **Random Baseline** | 10% | +69.55% improvement |
| **Training Time** | ~45 minutes | CPU-optimized |
| **Model Parameters** | ~400,000 | Lightweight architecture |
| **Training Epochs** | 20 | Converged smoothly |

### Model Architecture

```
Input: 32×32×3 RGB images (CIFAR-10)
    ↓
┌─────────────────────────────────┐
│  Convolutional Block 1          │
│  Conv2d(3→32) + BatchNorm       │
│  ReLU + MaxPool2d               │
│  Output: 16×16×32               │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Convolutional Block 2          │
│  Conv2d(32→64) + BatchNorm      │
│  ReLU + MaxPool2d               │
│  Output: 8×8×64                 │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Convolutional Block 3          │
│  Conv2d(64→128) + BatchNorm     │
│  ReLU + MaxPool2d               │
│  Output: 4×4×128                │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Classifier                     │
│  Flatten → Linear(2048→256)     │
│  ReLU + Dropout(0.5)            │
│  Linear(256→10)                 │
└─────────────────────────────────┘
    ↓
Output: 10 class predictions
```

---

## Project Structure

```
pytorch-image-classification/
│
├── notebooks/
│   ├── 01_data_exploration_BEGINNER.ipynb    # Data loading & visualization
│   └── 02_custom_cnn_BEGINNER.ipynb          # Model training (79.55% accuracy)
│
├── models/
│   └── custom_cnn_best.pth                    # Trained model weights (~1.5MB)
│
├── results/
│   └── visualizations/
│       ├── sample_images.png                  # CIFAR-10 samples (100 images)
│       ├── class_distribution.png             # Dataset balance visualization
│       ├── sample_batch.png                   # Batch visualization
│       └── custom_cnn_training.png            # Training curves
│
├── data/                                      # CIFAR-10 (auto-downloaded)
│   └── raw/
│
├── README.md                                  # This file
└── PROJECT_REFERENCE.md                       # Complete technical documentation
```

---

## Quick Start

### Prerequisites

- Python 3.8+
- 4GB RAM minimum
- ~500MB disk space

### Installation

```bash
# Clone repository
git clone https://github.com/imadniz/pytorch-image-classification.git
cd pytorch-image-classification

# Create virtual environment
python -m venv pytorch_env

# Activate environment
# Windows:
pytorch_env\Scripts\activate
# Mac/Linux:
source pytorch_env/bin/activate

# Install dependencies
pip install torch torchvision numpy pandas matplotlib seaborn jupyter
```

### Run Notebooks

```bash
# Start Jupyter
jupyter notebook

# Open and run in order:
# 1. notebooks/01_data_exploration_BEGINNER.ipynb
# 2. notebooks/02_custom_cnn_BEGINNER.ipynb
```

---

## Key Technical Decisions

### 1. Custom Architecture Design
**Decision:** Built 3-block CNN with progressive filter increase (32→64→128)

**Rationale:**
- Captures hierarchical features (edges → shapes → objects)
- BatchNorm for training stability
- Dropout (0.5) prevents overfitting

**Result:** 79.55% accuracy, beating expected 65-75% range

### 2. CPU Optimization  
**Challenge:** Encountered PyTorch/CUDA 13.1 compatibility issues

**Decision:** Optimized for CPU training instead of debugging GPU setup

**Approach:**
- Appropriate batch size (256)
- Efficient data loading
- Reasonable training time (~45 minutes)

**Learning:** Flexibility to work in constrained environments

### 3. Data Augmentation
**Implementation:**
- Random horizontal flips (p=0.5)
- Random crops with padding
- Normalization using CIFAR-10 statistics

**Impact:** Improved generalization, prevented overfitting

---

## What I Learned

### PyTorch Fundamentals
- **Tensors vs NumPy**: GPU-compatible arrays, automatic differentiation
- **DataLoaders**: Efficient batching and shuffling
- **nn.Module**: Model definition and forward pass
- **Training Loops**: Manual implementation vs scikit-learn's `.fit()`
- **Device Management**: CPU/GPU handling

### Deep Learning Concepts
- **Convolutional Layers**: Spatial pattern detection
- **Pooling**: Dimensionality reduction
- **Activation Functions**: Non-linearity (ReLU)
- **Batch Normalization**: Training stabilization
- **Dropout**: Regularization technique
- **Backpropagation**: Gradient computation and weight updates

### Production Considerations
- Hardware constraints impact model selection
- Training time vs accuracy trade-offs
- Model complexity must match available compute
- Environment configuration challenges

---

## Documentation Philosophy

All notebooks include:

- **Extensive Comments**: Every line explained
- **Concept Comparisons**: PyTorch vs scikit-learn patterns
- **Visual Diagrams**: Architecture and data flow
- **"Why" Explanations**: Rationale behind decisions
- **Analogies**: Complex concepts in simple terms

**Target Audience:** Data scientists transitioning from traditional ML to deep learning

### Translation Guide: scikit-learn → PyTorch

```python
# scikit-learn                      # PyTorch
import numpy as np                  import torch
X_train (numpy array)              train_loader (DataLoader)
model.fit(X, y)                    # Manual training loop
model.predict(X)                   model(X) with torch.no_grad()
model.score(X, y)                  # Manual accuracy calculation
```

---

## Technical Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Framework** | PyTorch | 2.10.0 |
| **Language** | Python | 3.8+ |
| **Vision** | torchvision | Latest |
| **Compute** | NumPy | Latest |
| **Visualization** | Matplotlib, Seaborn | Latest |
| **Dataset** | CIFAR-10 | 60,000 images |
| **Hardware** | CPU (optimized) | Compatible with GPU |

---

## Training Process

### Dataset: CIFAR-10
- **Training Images:** 50,000
- **Test Images:** 10,000
- **Image Size:** 32×32 pixels (RGB)
- **Classes:** 10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
- **Balance:** Perfect (5,000 per class in training)

### Training Configuration
```python
Batch Size: 256
Epochs: 20
Optimizer: Adam (lr=0.001, weight_decay=1e-4)
Loss Function: CrossEntropyLoss
Scheduler: ReduceLROnPlateau
Data Augmentation: RandomFlip + RandomCrop
```

---

## Coming from Traditional ML

**My Background:** 4+ years with scikit-learn, XGBoost, pandas

**This project bridges:**
- Structured data (XGBoost) → Unstructured data (Images)
- Automatic APIs (`.fit()`) → Manual control (training loops)
- Traditional ML → Deep Learning

**Other Projects:**
1. **Uplift Modeling** - Causal inference (XGBoost)
2. **CTR Prediction** - Feature engineering (XGBoost)
3. **Movie Recommendations** - Collaborative filtering
4. **Sentiment Analysis** - NLP (BERT, Transformers)
5. **PyTorch Image Classification** - Deep Learning (CNN) ← This project

---

## Challenges & Solutions

### Challenge 1: GPU Compatibility
**Problem:** PyTorch CUDA 12.1 wheels incompatible with system CUDA 13.1

**Solution:**
- Configured project for CPU training
- Optimized batch sizes and architecture
- Documented hardware considerations

**Outcome:** Successfully completed training, learned hardware flexibility

### Challenge 2: Accuracy Target
**Goal:** Match or exceed typical 65-75% range for custom CNNs

**Approach:**
- Iterative architecture design
- Appropriate regularization
- Effective data augmentation

**Outcome:** Achieved 79.55% - above target range!

---

## Performance Analysis

### Comparison to Benchmarks
| Approach | Typical Accuracy | Our Result |
|----------|------------------|------------|
| Random Guessing | 10% | - |
| Shallow CNN | 50-60% | - |
| **Custom CNN (Ours)** | **65-75%** | **79.55%** ✓ |
| ResNet18 (Transfer Learning) | 85-95% | Not implemented |

---

## Interview Talking Points

### "Tell me about your PyTorch project"

> "I built an image classification system to learn PyTorch fundamentals. Coming from 4+ years with scikit-learn and XGBoost, I wanted to deeply understand neural networks, so I built a CNN from scratch rather than just using pre-trained models.
>
> Achieved 79.55% accuracy on CIFAR-10, exceeding the typical 65-75% range for custom CNNs. The project includes extensive beginner-friendly documentation because explaining concepts solidified my understanding and demonstrates the communication skills needed when working with stakeholders.
>
> I encountered GPU compatibility issues and adapted the project for CPU training, which taught me about hardware constraints in production ML - not every solution needs cutting-edge GPUs, sometimes efficient architectures work better."

### "What challenges did you face?"

> "The biggest challenge was PyTorch/CUDA compatibility. Rather than spending days debugging GPU setup, I made a practical decision to optimize for CPU training. This actually became a learning opportunity - it forced me to think about model efficiency and hardware constraints, which are critical in production environments where you don't always have ideal resources."

---

## Future Improvements

With additional time/resources:

**Technical:**
- Implement transfer learning for comparison
- Try advanced augmentation (Mixup, CutMix)
- Experiment with learning rate schedules
- Add ensemble methods

**Deployment:**
- Build Flask API for model serving
- Create web interface for image upload
- Deploy on cloud platform
- Optimize for inference speed

---

## Contact

**Imad Nizami**
- **GitHub:** [github.com/imadniz](https://github.com/imadniz)
- **LinkedIn:** [linkedin.com/in/imadnizami](https://linkedin.com/in/imadnizami)

---

## License

This project is licensed under the MIT License - feel free to use for learning purposes.

---

## Acknowledgments

- **Dataset:** CIFAR-10 by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton
- **Framework:** PyTorch team and community
- **Inspiration:** Andrew Ng's Deep Learning Specialization

---

**Built with fundamental understanding and practical constraints in mind**

*Last Updated: January 2026*
