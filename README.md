# 1×1 Convolution and Mini ResNet on CIFAR-10

<p align="center">
  <b>PyTorch · CIFAR-10 · 1×1 Convolution · Residual Block · Projection Shortcut · Mini ResNet</b>
</p>

## Overview

이 프로젝트는 $1\times1$ convolution과 residual connection의 동작을 직접 확인한 뒤, 이를 이용해 작은 ResNet classifier를 구현하고 CIFAR-10에서 학습하는 것을 목표로 한다.

단순히 `torchvision.models.resnet`을 불러와 사용하는 데서 끝내지 않고, $1\times1$ convolution의 channel projection, identity shortcut, projection shortcut을 순서대로 구현한다. 이후 두 shortcut을 하나의 reusable `ResidualBlock`으로 통합하고, residual block을 여러 stage에 쌓아 Mini ResNet을 구성한다.

최종 모델은 학습 시간을 줄이기 위해 CIFAR-10 training set 중 10,000개 sample만 사용해 5 epoch 학습했다.

프로젝트는 하나의 Jupyter Notebook으로 구성되어 있다.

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

첫 번째 부분에서는 $1\times1$ convolution이 feature map에서 어떻게 동작하는지 확인한 뒤, ResNet의 residual block을 단계적으로 구현한다.

### 1×1 Convolution

Input tensor의 shape를 `(4, 64, 32, 32)`로 설정하고 $64\rightarrow128$ channel projection을 수행하는 $1\times1$ convolution을 적용했다.

```python
nn.Conv2d(
    in_channels=64,
    out_channels=128,
    kernel_size=1,
    stride=1,
    padding=0
)
```

Output shape는 `(4, 128, 32, 32)`이 되었다.

```mermaid
flowchart LR
    A["Input Feature Map<br/>64 × 32 × 32"]
    B["1×1 Convolution<br/>64 → 128"]
    C["Output Feature Map<br/>128 × 32 × 32"]

    A --> B --> C
```

$1\times1$ convolution은 neighboring spatial position을 결합하지 않고 각 위치에서 channel 방향의 linear transformation을 수행한다.

특정 위치 $(i,j)$의 channel vector를 $x_{i,j}$라고 하면,

$$
z_{i,j}=Wx_{i,j}+b
$$

로 볼 수 있다.

따라서 spatial resolution은 그대로 유지하면서 channel dimension만 변경할 수 있다.

### Parameter Comparison

동일한 $64\rightarrow128$ channel transformation에 대해 $1\times1$ convolution과 $3\times3$ convolution의 parameter 수를 비교했다.

| Convolution | Weight Shape      | Parameters |
| ----------- | ----------------- | ---------: |
| $1\times1$  | `(128, 64, 1, 1)` |      8,320 |
| $3\times3$  | `(128, 64, 3, 3)` |     73,856 |

$1\times1$ convolution은 spatial neighborhood를 처리하지 않는 대신 적은 parameter로 channel dimension을 변환할 수 있다.

### Identity Shortcut

Input과 output shape가 동일한 경우에는 입력 $x$를 그대로 shortcut branch로 전달했다.

Residual branch가 $F(x)$를 학습하면 block의 output은

$$
y=F(x)+x
$$

가 된다.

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

Residual branch가 $F(x)\approx0$을 학습하면 output은 $x$에 가까워진다. 이를 통해 여러 layer를 통과하면서도 identity mapping을 비교적 쉽게 표현할 수 있다.

### Projection Shortcut

Residual branch에서 channel 수 또는 spatial resolution이 변경되면 원래 input과 직접 addition을 수행할 수 없다.

예를 들어

$$
64\times32\times32
\rightarrow
128\times16\times16
$$

로 변환하는 block에서는 shortcut에도 $1\times1$ convolution을 적용했다.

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

Projection shortcut은

$$
y=F(x)+W_sx
$$

형태가 되며, $1\times1$ convolution이 channel projection과 downsampling을 동시에 수행한다.

### Reusable Residual Block

Identity shortcut과 projection shortcut을 각각 별도의 class로 구현한 뒤, 최종적으로 하나의 reusable `ResidualBlock`으로 통합했다.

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

Input/output channel이 같고 stride가 1이면 identity shortcut을 사용하고, shape가 변경되면 projection shortcut을 사용한다.

이를 통해

```python
ResidualBlock(64, 64, stride=1)
ResidualBlock(64, 128, stride=2)
```

와 같은 서로 다른 block을 하나의 class로 표현할 수 있도록 했다.

---

## 02. Mini ResNet Training

두 번째 부분에서는 직접 구현한 `ResidualBlock`을 여러 개 쌓아 CIFAR-10 classification을 위한 Mini ResNet을 구성하고 학습한다.

### Dataset

CIFAR-10은 `32 × 32` RGB image와 10개의 class로 구성된 image classification dataset이다.

이번 실험에서는 학습 시간을 줄이기 위해 원래 50,000개의 training image 중 10,000개만 사용했다. Test set은 전체 10,000개를 사용했다.

| Split | Samples |
| ----- | ------: |
| Train |  10,000 |
| Test  |  10,000 |

Image는 `ToTensor()` 이후 각 RGB channel에 대해 mean `0.5`, standard deviation `0.5`로 normalization했다.

### Architecture

Mini ResNet은 세 개의 residual stage로 구성했다.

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

Stage가 바뀔 때 spatial resolution은 절반으로 줄이고 channel 수는 두 배로 늘렸다.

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

Stage 내부에서는 동일한 width와 resolution을 유지하는 residual block을 추가로 사용했다.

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

Global Average Pooling을 사용해 각 channel의 spatial activation을 하나의 값으로 줄인 뒤 최종 linear layer에 전달했다.

### Training Setup

```text
Loss          : CrossEntropyLoss
Optimizer     : Adam
Learning rate : 0.001
Epochs        : 5
Batch size    : 128
Train samples : 10,000
```

Softmax는 model 마지막에 따로 적용하지 않았다. `CrossEntropyLoss`가 raw logits를 입력으로 받기 때문이다.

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

5 epoch 동안 training loss는 `1.6755 → 0.8982`로 감소했고 training accuracy는 `36.59% → 67.92%`로 증가했다.

짧은 학습과 10,000개의 training subset만 사용했음에도 직접 구현한 residual architecture가 실제 CIFAR-10에서 정상적으로 optimization되는 것을 확인했다.

---

## Final Results

| Metric               |     Result |
| -------------------- | ---------: |
| Final Train Accuracy | **67.92%** |
| Test Accuracy        | **51.30%** |
| Test Loss            | **1.4657** |

Train accuracy와 test accuracy 사이에는 약 `16.62%p`의 gap이 나타났다.

Training subset을 10,000개로 제한하고 5 epoch만 학습했으며, data augmentation, learning-rate scheduling, weight decay 등의 추가적인 성능 최적화는 적용하지 않았다.

따라서 이 결과는 CIFAR-10 최고 성능을 목표로 한 benchmark가 아니라 직접 구현한 residual architecture의 학습 동작을 확인한 결과이다.

---

## What I Learned

* $1\times1$ convolution을 channel-wise linear transformation으로 해석하는 방법
* $1\times1$ convolution을 이용한 channel projection과 parameter reduction
* $F(x)+x$ 형태의 identity shortcut 구현
* tensor shape가 달라질 때 $1\times1$ convolution으로 projection shortcut을 구성하는 방법
* `nn.Identity()`와 `nn.Sequential()`을 이용해 reusable residual block을 구현하는 방법
* residual block의 depth와 feature channel의 width를 이용해 CNN architecture를 구성하는 방법
* spatial resolution을 줄이면서 channel 수를 늘리는 CNN의 일반적인 stage design
* Global Average Pooling을 이용한 convolutional feature aggregation
* 직접 구현한 Mini ResNet을 CIFAR-10에서 학습하고 평가하는 과정

---

## Limitations

이 프로젝트의 목적은 CIFAR-10에서 높은 classification accuracy를 얻는 것이 아니라 $1\times1$ convolution과 ResNet architecture를 직접 구현하고 그 동작을 확인하는 것이다.

따라서 전체 50,000개의 training set 대신 10,000개의 subset만 사용했고, 학습도 5 epoch로 제한했다. Data augmentation, learning-rate scheduling, weight decay, deeper/wider architecture 등의 성능 개선 기법은 적용하지 않았다.

또한 architecture의 depth와 width에 대한 systematic ablation은 수행하지 않았다. Mini ResNet의 `32 → 64 → 128` channel progression과 stage당 2개의 residual block은 계산량을 작게 유지하면서 ResNet의 기본 stage 구조를 확인하기 위해 선택했다.

이러한 요소들은 더 큰 ResNet 또는 이후의 modern CNN architecture를 다룰 때 확장할 수 있다.

---

## Run

필요한 주요 package:

```bash
pip install torch torchvision matplotlib
```

Notebook 실행:

```text
notebooks/01_resnet_1x1.ipynb
```

CIFAR-10은 `torchvision.datasets.CIFAR10`을 통해 다운로드한다.

---

## Project Scope

이 repository는 **$1\times1$ convolution과 residual architecture의 구현**에 집중한다.

CIFAR-10 classification 자체의 성능 최적화보다는 channel projection, identity/projection shortcut, reusable residual block, stage-based Mini ResNet architecture를 하나의 작은 end-to-end project로 정리했다.

---

## References

* Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun.
  **Deep Residual Learning for Image Recognition.** CVPR 2016.

* DeepLearning.AI, Convolutional Neural Networks — CNN Architecture Case Studies.

* PyTorch Documentation — `Conv2d`, `BatchNorm2d`, `AdaptiveAvgPool2d`.
