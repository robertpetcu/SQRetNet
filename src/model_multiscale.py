


from __future__ import annotations

import torch
from torch import Tensor, nn


class ConvBNReLU(nn.Sequential):


    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size trebuie sa fie impar")
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class MultiScaleBlock(nn.Module):


    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if out_channels % 4 != 0:
            raise ValueError("out_channels trebuie sa fie divizibil cu 4")


        c1 = out_channels // 4
        c3 = out_channels // 2
        c5 = out_channels // 4

        self.branch_1x1 = ConvBNReLU(in_channels, c1, kernel_size=1)
        self.branch_3x3 = ConvBNReLU(in_channels, c3, kernel_size=3)
        self.branch_5x5 = ConvBNReLU(in_channels, c5, kernel_size=5)
        self.fusion = ConvBNReLU(out_channels, out_channels, kernel_size=3)

    def forward(self, x: Tensor) -> Tensor:

        x = torch.cat(
            (
                self.branch_1x1(x),
                self.branch_3x3(x),
                self.branch_5x5(x),
            ),
            dim=1,
        )
        return self.fusion(x)


class MultiScaleCNN(nn.Module):


    def __init__(self, num_classes: int = 5, dropout: float = 0.3) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes trebuie sa fie >= 2")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout trebuie sa fie in [0, 1)")

        channels = (3, 16, 32, 64, 128, 256)
        blocks: list[nn.Module] = []
        for idx, (in_ch, out_ch) in enumerate(zip(channels[:-1], channels[1:])):
            blocks.append(MultiScaleBlock(in_ch, out_ch))
            if idx < 4:
                blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(output_size=1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)
