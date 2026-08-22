# 1×1 Convolution and Mini ResNet on CIFAR-10
[한국어](README_KR.md)

<p align="center">
  <b>PyTorch · CIFAR-10 · 1×1 Convolution · Residual Block · Projection Shortcut · Mini ResNet</b>
</p>

## Overview

This project explores the core components of ResNet by first examining $1\times1$ convolution and residual connections, and then building and training a small ResNet classifier on CIFAR-10.

Instead of directly using `torchvision.models.resnet`, the project implements channel projection with $1\times1$ convolution, identity shortcuts, and projection shortcuts step by step. These components are then combined into a reusable `ResidualBlock`, which is stacked across multiple stages to construct a Mini ResNet.

To keep the experiment computationally lightweight, the final model was trained for 5 epochs using 10,000 samples from the CIFAR-10 training set.

The project consists of one Jupyter Notebook.

```text
resnet-1x1-cifar10/
├── README.md
├── README_KR.md
├── notebooks/
│   └── 01_resnet_1x1.ipynb
└── results/
    └── figures/
        ├── training_loss.png
        └── training_accuracy.png
```

---

## 01. 1×1 Convolution and Residual Blocks

The first part examines how $1\times1$ convolution operates on feature maps and then implements the main components of a ResNet residual block.

### 1×1 Convolution

An input tensor with shape `(4, 64, 32, 32)` was passed through a $1\times1$ convolution that performs a $64\rightarrow128$ channel projection.

```python
nn.Conv2d(
    in_channels=64,
    out_channels=128,
    kernel_size=1,
    stride=1,
    padding=0
)
```

The resulting output shape was `(4, 128, 32, 32)`.

```mermaid
flowchart LR
    A["Input Feature Map<br/>64 × 32 × 32"]
    B["1×1 Convolution<br/>64 → 128"]
    C["Output Feature Map<br/>128 × 32 × 32"]

    A --> B --> C
```

A $1\times1$ convolution does not combine neighboring spatial positions. Instead, it applies a linear transformation across channels at each location.

For a channel vector $x_{i,j}$ at spatial position $(i,j)$,

$$
z_{i,j}=Wx_{i,j}+b.
$$

The spatial resolution is therefore preserved while the channel dimension can change.

### Parameter Comparison

The number of parameters in $1\times1$ and $3\times3$ convolutions was compared for the same $64\rightarrow128$ channel transformation.

| Convolution | Weight Shape      | Parameters |
| ----------- | ----------------- | ---------: |
| $1\times1$  | `(128, 64, 1, 1)` |      8,320 |
| $3\times3$  | `(128, 64, 3, 3)` |     73,856 |

A $1\times1$ convolution therefore provides an efficient way to transform feature channels without processing a spatial neighborhood.

### Identity Shortcut

When the input and output tensors have the same shape, the input $x$ can be directly passed through the shortcut branch.

If the residual branch learns $F(x)$, the block output is

$$
y=F(x)+x.
$$

```mermaid
flowchart LR
    A["Input x<br/>64 × 32 × 32"]
    B["3×3 Conv"]
    C["BatchNorm + ReLU"]
    D["3×3 Conv"]
    E["BatchNorm"]
    F["Identity"]
    G["Add"]
    H["ReLU"]
    I["Output<br/>64 × 32 × 32"]

    A --> B --> C --> D --> E --> G
    A --> F --> G
    G --> H --> I
```

If the residual branch learns $F(x)\approx0$, the block output becomes close to $x$. This makes identity mappings easier to represent across multiple layers.

### Projection Shortcut

The original input cannot be directly added to the residual output when the channel dimension or spatial resolution changes.

For example, consider a block that performs

$$
64\times32\times32
\rightarrow
128\times16\times16.
$$

A $1\times1$ convolution was applied to the shortcut branch to match the tensor shapes.

```mermaid
flowchart LR

    subgraph A["Identity Shortcut"]
        A1["64 × 32 × 32"]
        A2["Residual Branch"]
        A3["Identity"]
        A4["Add"]
        A5["64 × 32 × 32"]

        A1 --> A2 --> A4
        A1 --> A3 --> A4
        A4 --> A5
    end

    subgraph B["Projection Shortcut"]
        B1["64 × 32 × 32"]
        B2["Residual Branch<br/>stride=2<br/>64 → 128"]
        B3["1×1 Conv<br/>stride=2<br/>64 → 128"]
        B4["Add"]
        B5["128 × 16 × 16"]

        B1 --> B2 --> B4
        B1 --> B3 --> B4
        B4 --> B5
    end
```

The projection shortcut can be written as

$$
y=F(x)+W_sx,
$$

where the $1\times1$ convolution performs both channel projection and downsampling.

### Reusable Residual Block

Identity and projection shortcuts were first implemented separately and then combined into a single reusable `ResidualBlock`.

```python
if stride != 1 or in_channels != out_channels:
    self.shortcut = nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=stride,
            bias=False
        ),
        nn.BatchNorm2d(out_channels)
    )
else:
    self.shortcut = nn.Identity()
```

An identity shortcut is used when the input/output channels are equal and the stride is 1. A projection shortcut is used whenever the tensor shape changes.

This allows the same class to represent both

```python
ResidualBlock(64, 64, stride=1)
ResidualBlock(64, 128, stride=2)
```

without defining separate block types.

---

## 02. Mini ResNet Training

The second part stacks the manually implemented `ResidualBlock` to construct and train a Mini ResNet for CIFAR-10 classification.

### Dataset

CIFAR-10 is a 10-class image classification dataset containing `32 × 32` RGB images.

To reduce training time, only 10,000 images from the original 50,000-image training set were used. The full 10,000-image test set was used for evaluation.

| Split | Samples |
| ----- | ------: |
| Train |  10,000 |
| Test  |  10,000 |

After `ToTensor()`, each RGB channel was normalized using mean `0.5` and standard deviation `0.5`.

### Architecture

The Mini ResNet consists of three residual stages.

```mermaid
flowchart TD
    A["Input<br/>3 × 32 × 32"]
    B["Stem<br/>3×3 Conv: 3 → 32<br/>BN + ReLU"]
    C["Stage 1<br/>ResidualBlock 32 → 32 × 2<br/>32 × 32 × 32"]
    D["Stage 2<br/>32 → 64<br/>Projection + Residual<br/>64 × 16 × 16"]
    E["Stage 3<br/>64 → 128<br/>Projection + Residual<br/>128 × 8 × 8"]
    F["Global Average Pooling<br/>128 × 1 × 1"]
    G["Flatten<br/>128"]
    H["Linear<br/>128 → 10"]

    A --> B --> C --> D --> E --> F --> G --> H
```

At each stage transition, the spatial resolution is reduced by half while the number of channels is doubled.

$$
32\times32
\rightarrow
16\times16
\rightarrow
8\times8
$$

$$
32
\rightarrow
64
\rightarrow
128
$$

Additional residual blocks within each stage preserve the same width and resolution.

### Shape Trace

| Stage                  | Output Shape   |
| ---------------------- | -------------- |
| Input                  | `3 × 32 × 32`  |
| Stem                   | `32 × 32 × 32` |
| Stage 1                | `32 × 32 × 32` |
| Stage 2                | `64 × 16 × 16` |
| Stage 3                | `128 × 8 × 8`  |
| Global Average Pooling | `128 × 1 × 1`  |
| Flatten                | `128`          |
| Linear                 | `10`           |

Global Average Pooling reduces the spatial activations of each channel to a single value before the final linear classifier.

### Training Setup

```text
Loss          : CrossEntropyLoss
Optimizer     : Adam
Learning rate : 0.001
Epochs        : 5
Batch size    : 128
Train samples : 10,000
```

Softmax was not explicitly applied at the final model layer because `CrossEntropyLoss` directly receives raw logits.

---

## Training Curves

### Loss

<p align="center">
  <img src="results/figures/training_loss.png" width="650">
</p>

### Accuracy

<p align="center">
  <img src="results/figures/training_accuracy.png" width="650">
</p>

Over five epochs, training loss decreased from `1.6755` to `0.8982`, while training accuracy increased from `36.59%` to `67.92%`.

Despite using only 10,000 training samples and a short training schedule, the manually implemented residual architecture successfully optimized on CIFAR-10.

---

## Final Results

| Metric               |     Result |
| -------------------- | ---------: |
| Final Train Accuracy | **67.92%** |
| Test Accuracy        | **51.30%** |
| Test Loss            | **1.4657** |

The difference between training and test accuracy was approximately `16.62%p`.

The experiment used only 10,000 training samples and five epochs. Data augmentation, learning-rate scheduling, weight decay, and other performance-oriented techniques were not applied.

The results should therefore be interpreted as a verification of the training behavior of the manually implemented residual architecture rather than as a CIFAR-10 performance benchmark.

---

## What I Learned

* How to interpret $1\times1$ convolution as a channel-wise linear transformation
* How $1\times1$ convolution performs efficient channel projection
* How to implement an identity shortcut using $F(x)+x$
* How to use $1\times1$ convolution for projection shortcuts when tensor shapes differ
* How to build a reusable residual block using `nn.Identity()` and `nn.Sequential()`
* How residual block depth and feature width affect CNN architecture design
* The common CNN pattern of reducing spatial resolution while increasing channel width
* How to aggregate convolutional features using Global Average Pooling
* How to train and evaluate a manually implemented Mini ResNet on CIFAR-10

---

## Limitations

The goal of this project was not to maximize CIFAR-10 classification accuracy, but to implement and examine the behavior of $1\times1$ convolution and ResNet architecture.

Only 10,000 samples from the 50,000-image training set were used, and training was limited to five epochs. Data augmentation, learning-rate scheduling, weight decay, deeper/wider architectures, and other performance improvements were not applied.

No systematic ablation over architecture depth or width was conducted. The `32 → 64 → 128` channel progression and two residual blocks per stage were selected to preserve the basic stage structure of ResNet while keeping computational cost small.

These components can be extended in later projects involving larger or more modern CNN architectures.

---

## Run

Main required packages:

```bash
pip install torch torchvision matplotlib
```

Notebook:

```text
notebooks/01_resnet_1x1.ipynb
```

CIFAR-10 is downloaded through `torchvision.datasets.CIFAR10`.

---

## Project Scope

This repository focuses on the **implementation of $1\times1$ convolution and residual architecture**.

Rather than optimizing CIFAR-10 classification performance, the project organizes channel projection, identity/projection shortcuts, reusable residual blocks, and a stage-based Mini ResNet into a small end-to-end implementation project.

---

## References

* DeepLearning.AI, Convolutional Neural Networks — CNN Architecture Case Studies.

* PyTorch Documentation — `Conv2d`, `BatchNorm2d`, `AdaptiveAvgPool2d`.
