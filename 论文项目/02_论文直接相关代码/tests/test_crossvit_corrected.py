import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.crossvit_corrected import CorrectedCrossViT


def test_corrected_crossvit_shapes_and_nontrivial_tokens():
    model = CorrectedCrossViT(dim=32, heads=4, depth=1)
    time = torch.randn(2, 8192, 3)
    spec = torch.randn(2, 3, 129, 125)
    logits, features = model(time, spec, return_features=True)
    assert logits.shape == (2, 15)
    assert features.shape == (2, 128)
    assert model.time_patch(time.transpose(1, 2)).shape[-1] > 1
    assert model.spec_patch(spec).flatten(2).shape[-1] > 1


def test_freeze_only_input_embeddings():
    model = CorrectedCrossViT(dim=32, heads=4, depth=1)
    model.freeze_input_embeddings()
    assert not any(p.requires_grad for p in model.time_patch.parameters())
    assert not any(p.requires_grad for p in model.spec_patch.parameters())
    assert any(p.requires_grad for p in model.time_encoder.parameters())
