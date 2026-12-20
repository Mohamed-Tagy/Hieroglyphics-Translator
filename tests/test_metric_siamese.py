"""Tests for the Siamese pieces of Track C that do not need the dataset."""

import numpy as np
import torch

from hieroglyph.classification.metric.siamese import EmbeddingNet, contrastive_loss, sample_pairs


def test_pairs_follow_their_labels():
    labels = ["A1"] * 5 + ["G17"] * 3 + ["N35"]  # N35 has a single crop
    pairs = sample_pairs(labels, 2000, 0.5, np.random.default_rng(0))
    for a, b, same in pairs:
        assert (labels[a] == labels[b]) == bool(same)
        if same and labels[a] != "N35":
            assert a != b  # a class with several crops pairs two different crops
    assert 0.4 < pairs[:, 2].mean() < 0.6


def test_loss_is_zero_for_perfect_pairs_and_positive_otherwise():
    x = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=1)
    same, different = torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])
    assert contrastive_loss(x, x, same, margin=0.5) == 0  # identical same-sign pairs
    assert contrastive_loss(x, x.flip(0), different, margin=0.5) == 0  # orthogonal, below margin
    assert contrastive_loss(x, x, different, margin=0.5) > 0  # identical but different signs
    assert contrastive_loss(x, x.flip(0), same, margin=0.5) > 0  # same sign but far apart


def test_embeddings_have_length_one():
    model = EmbeddingNet(embedding_size=16, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(3, 3, 64, 64))
    assert out.shape == (3, 16)
    assert torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)
