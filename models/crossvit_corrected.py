"""Corrected token-level time-frequency CrossViT for PMSM current diagnosis."""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenEncoder(nn.Module):
    def __init__(self, dim: int, heads: int, depth: int, dropout: float, max_tokens: int):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, max_tokens + 1, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] > self.pos.shape[1] - 1:
            raise ValueError(f"token count {tokens.shape[1]} exceeds {self.pos.shape[1] - 1}")
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        sequence = torch.cat((cls, tokens), dim=1)
        sequence = sequence + self.pos[:, : sequence.shape[1]]
        return self.norm(self.encoder(sequence))


class CorrectedCrossViT(nn.Module):
    """Two-view Transformer with non-degenerate bidirectional token attention.

    The time class token attends all spectrogram patch tokens, and the
    spectrogram class token attends all time patch tokens. Cross-attention is
    performed before pooling; unlike the legacy implementation, its key/value
    sequence length is greater than one.
    """

    def __init__(
        self, num_classes: int = 15, dim: int = 96, heads: int = 4,
        depth: int = 2, dropout: float = 0.15,
    ):
        super().__init__()
        # 8192 samples -> 64 temporal tokens.
        self.time_patch = nn.Sequential(
            nn.Conv1d(3, dim, kernel_size=256, stride=128, padding=64),
            nn.GELU(),
        )
        # Native STFT 3 x 129 x 125 -> about 8 x 16 = 128 spectral tokens.
        self.spec_patch = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=(17, 9), stride=(16, 8), padding=(4, 2)),
            nn.GELU(),
        )
        self.time_encoder = TokenEncoder(dim, heads, depth, dropout, max_tokens=66)
        self.spec_encoder = TokenEncoder(dim, heads, depth, dropout, max_tokens=144)
        self.time_from_spec = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.spec_from_time = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.time_cross_norm = nn.LayerNorm(dim)
        self.spec_cross_norm = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim * 4), nn.Linear(dim * 4, dim * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim * 2, num_classes),
        )
        self.feature_dim = dim * 4

    def encode(self, time_x: torch.Tensor, spec_x: torch.Tensor) -> torch.Tensor:
        # time_x: B,T,3; spec_x: B,3,F,Tf
        time_tokens = self.time_patch(time_x.transpose(1, 2)).transpose(1, 2)
        spec_map = self.spec_patch(spec_x)
        spec_tokens = spec_map.flatten(2).transpose(1, 2)
        time_sequence = self.time_encoder(time_tokens)
        spec_sequence = self.spec_encoder(spec_tokens)

        time_cls = time_sequence[:, :1]
        spec_cls = spec_sequence[:, :1]
        time_context, _ = self.time_from_spec(
            time_cls, spec_sequence[:, 1:], spec_sequence[:, 1:], need_weights=False,
        )
        spec_context, _ = self.spec_from_time(
            spec_cls, time_sequence[:, 1:], time_sequence[:, 1:], need_weights=False,
        )
        fused_time = self.time_cross_norm(time_cls + time_context).squeeze(1)
        fused_spec = self.spec_cross_norm(spec_cls + spec_context).squeeze(1)
        # Retain global patch evidence as a residual representation instead of
        # forcing the classifier to recover everything through two CLS tokens.
        time_global = time_sequence[:, 1:].mean(dim=1)
        spec_global = spec_sequence[:, 1:].mean(dim=1)
        return torch.cat((fused_time, fused_spec, time_global, spec_global), dim=1)

    def forward(
        self, time_x: torch.Tensor, spec_x: torch.Tensor, return_features: bool = False,
    ):
        features = self.encode(time_x, spec_x)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits

    def freeze_input_embeddings(self) -> None:
        for module in (self.time_patch, self.spec_patch):
            for parameter in module.parameters():
                parameter.requires_grad = False
