# 1×1 Convolution and Mini ResNet on CIFAR-10

**한국어** · [English](README_EN.md)

## Overview

ResNet을 공부하면서 입력과 출력의 크기가 달라지는 구간에서 두 경로를 어떻게 연결하는지 직접 구현해 보고 싶었다. 특히 이때 Shortcut에 쓰이는 1×1 Convolution이 어떤 역할을 하는지 확인하고자 했다.

먼저 1×1 Convolution과 3×3 Convolution의 출력 크기와 파라미터 수를 비교했다. 이후 Identity Shortcut과 Projection Shortcut을 각각 구현하고, 두 방식을 하나의 `ResidualBlock`으로 합쳤다. 이 블록 여섯 개로 Mini ResNet을 구성해 CIFAR-10 이미지를 분류했다.

이 과정에서 1×1 Convolution이 같은 위치에 있는 여러 채널의 값을 어떻게 조합하는지 이해했다. 필터 수로 출력 채널 수를 정하고 stride로 가로와 세로의 크기를 조절해 두 경로의 출력을 더할 수 있었다.

[실습 노트북](notebooks/01_resnet_1x1.ipynb) · [학습 기록](results/training_history.csv)

## 1. 1×1 Convolution

64개의 채널을 가진 32 × 32 Feature Map에 1×1 필터 128개를 적용했다. 필터 하나는 한 위치에서 채널 값 64개에 각각 가중치를 곱해 더하고 bias를 더한다. 같은 위치에 필터 128개를 적용하면 64개의 값이 128개의 값으로 바뀐다.

가로와 세로를 그대로 유지한 상태에서 3×3 Convolution과 파라미터 수를 비교했다. 두 경우 모두 stride는 1이고, 3×3 Convolution에만 한 칸씩 padding을 넣었다.

| Kernel | 필터 하나가 사용하는 입력값 수 | 출력 크기 (C × H × W) | 파라미터 수 (bias 포함) |
| --- | ---: | ---: | ---: |
| 1×1 | 64 | 128 × 32 × 32 | 8,320 |
| 3×3 | 576 | 128 × 32 × 32 | 73,856 |

3×3 필터는 중심을 포함한 9개 위치의 채널 값을 함께 사용한다. 1×1 필터는 한 위치의 값만 사용하므로 같은 수의 출력 채널을 만드는 데 필요한 가중치가 3×3 필터의 1/9이다.

## 2. Residual Block

Residual Block에서는 두 번의 3×3 Convolution을 거친 결과에 Shortcut으로 전달한 값을 더한 뒤 ReLU를 적용했다. 두 경로의 값을 같은 위치끼리 더할 수 있도록 입력과 출력의 크기에 따라 Shortcut을 다르게 구성했다.

- **Identity Shortcut** — 입력과 출력이 모두 `64 × 32 × 32`이면 입력을 그대로 더했다.
- **Projection Shortcut** — 입력이 `64 × 32 × 32`이고 출력이 `128 × 16 × 16`이면 Shortcut에 1×1 Convolution과 Batch Normalization을 적용했다. 필터를 128개 사용하고 stride를 2로 두어 채널 수를 두 배로 늘리면서 가로와 세로를 절반으로 줄였다.

두 경우를 따로 구현해 출력 크기를 확인한 뒤, 하나의 클래스에서 채널 수와 stride에 따라 Shortcut을 선택하도록 했다.

```python
if stride != 1 or in_channels != out_channels:
    self.shortcut = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
        nn.BatchNorm2d(out_channels),
    )
else:
    self.shortcut = nn.Identity()
```

## 3. Mini ResNet

첫 번째 3×3 Convolution에서 RGB 이미지의 채널 수를 3개에서 32개로 늘렸다. 이후 세 개의 Stage에 Residual Block을 두 개씩 배치했다.

| Stage | 첫 번째 블록의 Shortcut | 두 번째 블록의 Shortcut | 출력 크기 (C × H × W) |
| --- | --- | --- | ---: |
| 1 | Identity | Identity | 32 × 32 × 32 |
| 2 | Projection | Identity | 64 × 16 × 16 |
| 3 | Projection | Identity | 128 × 8 × 8 |

실제 모델에서 Projection Shortcut을 쓴 곳은 Stage 2와 Stage 3의 첫 번째 블록이다. 나머지 네 블록에서는 채널 수와 가로, 세로가 모두 유지돼 입력을 그대로 더할 수 있었다.

마지막에는 Global Average Pooling으로 각 채널의 8 × 8 영역을 평균 냈다. 이렇게 얻은 값 128개를 Linear layer에 넣어 10개 클래스의 점수를 구했다.

## 4. Results

학습 시간을 줄이기 위해 CIFAR-10 학습 이미지 50,000장 중 앞의 10,000장을 사용했다. Batch size는 128, learning rate는 0.001로 설정하고 Adam과 Cross-Entropy Loss를 사용해 5 epoch 동안 학습했다.

![Mini ResNet의 epoch별 학습 정확도](results/figures/training_accuracy.png)

첫 번째 epoch에서 마지막 epoch까지 학습 정확도는 36.59%에서 67.92%로 올랐고, [학습 loss](results/figures/training_loss.png)는 1.6755에서 0.8982로 줄었다. 학습 정확도는 각 배치에서 가중치를 갱신하기 직전의 예측을 모아 계산했다.

학습을 마친 모델은 테스트 이미지 10,000장 중 5,130장을 맞혔다. **Test Accuracy는 51.30%**, Test Loss는 1.4657이었다.

이번 실습에서는 두 종류의 Shortcut을 연결한 모델이 실제로 학습되는 것까지 확인했다. 같은 구조에서 Shortcut을 제거한 모델은 따로 학습하지 않아, Residual Connection이 정확도에 미친 영향은 비교하지 않았다.

## Run

저장소 최상위 폴더에서 아래 명령을 실행한 뒤 [노트북](notebooks/01_resnet_1x1.ipynb)을 위에서부터 실행한다.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

CIFAR-10은 `data/`에 자동으로 내려받는다. 마지막 셀을 실행하면 `results/`의 학습 기록과 그래프를 새 결과로 덮어쓴다. 원래 실습에서는 난수 시드를 고정하지 않아 실행할 때마다 결과가 달라질 수 있다.

## References

- DeepLearning.AI, *Convolutional Neural Networks*, CNN Architecture Case Studies
- PyTorch, `Conv2d`, `BatchNorm2d`, `AdaptiveAvgPool2d`
