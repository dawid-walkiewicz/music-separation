from typing import Tuple, List
import torch
from torch import nn, Tensor
from torch.nn import functional as F


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=(2, 2))
        self.bn = nn.BatchNorm2d(
            num_features=out_channels,
            track_running_stats=True,
            eps=1e-3,
            momentum=0.01,
        )
        self.relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, input: Tensor) -> Tuple[Tensor, Tensor]:
        down = self.conv(F.pad(input, (1, 2, 1, 2), "constant", 0))
        return down, self.relu(self.bn(down))


class DecoderBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, dropout_prob: float = 0.0
    ) -> None:
        super().__init__()
        self.tconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=5, stride=2
        )
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(
            out_channels, track_running_stats=True, eps=1e-3, momentum=0.01
        )
        self.dropout = nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, input: Tensor) -> Tensor:
        up = self.tconv(input)
        # reverse padding
        l, r, t, b = 1, 2, 1, 2
        up = up[:, :, l:-r, t:-b]
        return self.dropout(self.bn(self.relu(up)))


class UNet(nn.Module):
    def __init__(
        self,
        n_layers: int = 6,
        in_channels: int = 2,
    ) -> None:
        super().__init__()

        # DownSample layers
        down_set = [in_channels] + [2 ** (i + 4) for i in range(n_layers)]
        self.encoder_layers = nn.ModuleList(
            [
                EncoderBlock(in_channels=in_ch, out_channels=out_ch)
                for in_ch, out_ch in zip(down_set[:-1], down_set[1:]) # (0, n-1)x(1, n)
            ]
        )

        # UpSample layers
        up_set = [1] + [2 ** (i + 4) for i in range(n_layers)]
        up_set.reverse()
        self.decoder_layers = nn.ModuleList(
            [
                DecoderBlock(
                    # doubled for concatenated inputs (skip connections)
                    in_channels=in_ch if i == 0 else in_ch * 2,
                    out_channels=out_ch,
                    #   50 % dropout... first 3 layers only
                    dropout_prob=0.5 if i < 3 else 0,
                )
                for i, (in_ch, out_ch) in enumerate(zip(up_set[:-1], up_set[1:]))
            ]
        )

        # reconstruct the final mask same as the original channels
        self.up_final = nn.Conv2d(1, out_channels=in_channels, kernel_size=4, dilation=2, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input (torch.Tensor): B x C x T x F

        Returns:
            mask (torch.Tensor): B x C x T x F
        """
        encoder_outputs_pre_act = [] # store pre-activation outputs for skip connections
        x = input
        for down in self.encoder_layers:
            conv, x = down(x)
            encoder_outputs_pre_act.append(conv)

        for i, up in enumerate(self.decoder_layers):
            if i == 0:
                x = up(encoder_outputs_pre_act.pop())
            else:
                # merge skip connection
                x = up(torch.concat([encoder_outputs_pre_act.pop(), x], dim=1))
        mask = self.sigmoid(self.up_final(x))
        return mask


class StemHead(nn.Module):
    """Small 2-layer conv head for a single stem mask prediction."""

    def __init__(self, in_channels: int, out_channels: int = 2) -> None:
        super().__init__()
        hidden = max(in_channels // 2, 16)
        self.conv1 = nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden, eps=1e-3, momentum=0.01)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(hidden, out_channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, in_channels, T, F) shared backbone features
        Returns:
            logits: (B, out_channels, T, F) mask logits (before softmax)
        """
        x = self.relu(self.bn1(self.conv1(x)))
        return self.conv2(x)


class MultiHeadUNet(nn.Module):
    """
    U-Net with shared encoder-decoder backbone and multiple small heads (one per stem).
    Returns mask logits of shape (B, S, C, T, F) where S = number of stems.
    """

    def __init__(
        self,
        stem_names: List[str],
        n_layers: int = 6,
        in_channels: int = 2,
    ) -> None:
        super().__init__()
        self.stem_names = list(stem_names)
        self.n_stems = len(self.stem_names)

        # Shared Encoder
        down_set = [in_channels] + [2 ** (i + 4) for i in range(n_layers)]
        self.encoder_layers = nn.ModuleList(
            [
                EncoderBlock(in_channels=in_ch, out_channels=out_ch)
                for in_ch, out_ch in zip(down_set[:-1], down_set[1:])
            ]
        )

        # Shared Decoder
        up_set = [1] + [2 ** (i + 4) for i in range(n_layers)]
        up_set.reverse()
        self.decoder_layers = nn.ModuleList(
            [
                DecoderBlock(
                    in_channels=in_ch if i == 0 else in_ch * 2,
                    out_channels=out_ch,
                    dropout_prob=0.5 if i < 3 else 0,
                )
                for i, (in_ch, out_ch) in enumerate(zip(up_set[:-1], up_set[1:]))
            ]
        )

        # Final shared upconv to get feature map with more channels for heads
        # Output: (B, head_in_channels, T, F)
        self.up_final = nn.Conv2d(1, out_channels=32, kernel_size=4, dilation=2, padding=3)
        self.up_bn = nn.BatchNorm2d(32, eps=1e-3, momentum=0.01)
        self.up_relu = nn.ReLU()

        # Per-stem heads: each outputs (B, in_channels, T, F) logits
        self.heads = nn.ModuleDict({
            name: StemHead(in_channels=32, out_channels=in_channels)
            for name in self.stem_names
        })

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input (torch.Tensor): B x C x T x F

        Returns:
            mask_logits (torch.Tensor): B x S x C x T x F (logits before softmax)
                where S is the number of stems in the order of self.stem_names
        """
        # Shared encoder
        encoder_outputs_pre_act = []
        x = input
        for down in self.encoder_layers:
            conv, x = down(x)
            encoder_outputs_pre_act.append(conv)

        # Shared decoder
        for i, up in enumerate(self.decoder_layers):
            if i == 0:
                x = up(encoder_outputs_pre_act.pop())
            else:
                x = up(torch.concat([encoder_outputs_pre_act.pop(), x], dim=1))

        # Shared final conv
        x = self.up_relu(self.up_bn(self.up_final(x)))  # (B, 32, T, F)

        # Per-stem heads -> stack to (B, S, C, T, F)
        stem_logits = [self.heads[name](x) for name in self.stem_names]  # list of (B, C, T, F)
        logits = torch.stack(stem_logits, dim=1)  # (B, S, C, T, F)

        return logits
