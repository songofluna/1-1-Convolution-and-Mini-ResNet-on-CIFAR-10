# 1×1 Convolution and Mini ResNet on CIFAR-10

[한국어](README.md) · **English**

## Overview

While studying ResNet, I wanted to implement a residual block whose input and output have different shapes. I was particularly interested in how a 1×1 convolution on the shortcut makes it possible to add the two branches.

I first compared the output shapes and parameter counts of 1×1 and 3×3 convolutions. I implemented identity and projection shortcuts separately, then combined them in a single `ResidualBlock` class. I stacked six of these blocks to build a Mini ResNet and trained it to classify CIFAR-10 images.

The exercise helped me understand how a 1×1 convolution combines channels at a single position. I could match the two branches by choosing the number of filters to set the output channel count and adjusting the stride to control the height and width.

[Notebook](notebooks/01_resnet_1x1.ipynb) · [Training history](results/training_history.csv)

## 1. 1×1 Convolution

I applied 128 filters of size 1×1 to a 32 × 32 feature map with 64 channels. At each position, one filter computes a weighted sum of the 64 channel values and adds a bias. Applying all 128 filters at that position turns 64 values into 128.

I compared the parameter counts of the two convolutions while keeping the spatial dimensions fixed. Both used a stride of one, and I added one pixel of padding to the 3×3 convolution.

| Kernel | Input values per filter at one position | Output shape (C × H × W) | Parameters including bias |
| --- | ---: | ---: | ---: |
| 1×1 | 64 | 128 × 32 × 32 | 8,320 |
| 3×3 | 576 | 128 × 32 × 32 | 73,856 |

A 3×3 filter uses the channel values at nine positions, including the center. A 1×1 filter uses a single position, so it needs one ninth as many weights for the same input and output channel counts.

## 2. Residual Block

Each block adds the shortcut output to the output of a branch with two 3×3 convolutions, then applies ReLU. I used two types of shortcuts to match the shapes for elementwise addition.

- **Identity shortcut** — When the input and output both had shape `64 × 32 × 32`, I added the input directly.
- **Projection shortcut** — When the shape changed from `64 × 32 × 32` to `128 × 16 × 16`, I used a 1×1 convolution followed by batch normalization on the shortcut. Using 128 filters with a stride of two doubled the channel count and halved the height and width.

After checking the output shapes of the two implementations, I combined them into one class that selects the shortcut based on channel counts and stride.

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

The initial 3×3 convolution maps the three RGB channels to 32 channels. I then arranged the six residual blocks into three stages of two blocks each.

| Stage | First shortcut | Second shortcut | Output shape (C × H × W) |
| --- | --- | --- | ---: |
| 1 | Identity | Identity | 32 × 32 × 32 |
| 2 | Projection | Identity | 64 × 16 × 16 |
| 3 | Projection | Identity | 128 × 8 × 8 |

Only the first blocks of stages 2 and 3 needed projection shortcuts. The other four blocks preserved the input shape, so I could add the input directly.

Global average pooling reduced each 8 × 8 feature map to its mean. I passed the resulting 128 values to a linear layer to produce scores for the ten classes.

## 4. Results

To keep training time short, I used the first 10,000 of the 50,000 CIFAR-10 training images. I trained for five epochs with Adam, cross-entropy loss, a batch size of 128 and a learning rate of 0.001.

![Mini ResNet training accuracy by epoch](results/figures/training_accuracy.png)

From the first epoch to the fifth, training accuracy rose from 36.59% to 67.92% and [training loss](results/figures/training_loss.png) fell from 1.6755 to 0.8982. I computed training accuracy using the predictions made on each batch before updating the weights.

The final model correctly classified 5,130 of the 10,000 test images, with **51.30% test accuracy** and a test loss of 1.4657.

This run showed that the network trained with both types of shortcuts in place. I did not train a matching model without shortcuts, so the results do not isolate the effect of residual connections on accuracy.

## Run

Run the following commands from the repository root, then open the [notebook](notebooks/01_resnet_1x1.ipynb) and run the cells in order.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

The notebook downloads CIFAR-10 to `data/`. Running the last cell overwrites the training history and plots in `results/`. The original run used no fixed random seed, so results can vary.

## References

- DeepLearning.AI, *Convolutional Neural Networks*, CNN Architecture Case Studies
- PyTorch, `Conv2d`, `BatchNorm2d`, `AdaptiveAvgPool2d`
