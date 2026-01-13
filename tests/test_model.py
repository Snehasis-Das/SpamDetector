# tests/test_model.py
import torch
from src import SpamClassifier


def test_model_forward_shape_and_range():
    model = SpamClassifier(input_dim=10)

    x = torch.randn(5, 10)
    y = model(x)

    assert y.shape == (5,)
    assert torch.all(y >= 0.0)
    assert torch.all(y <= 1.0)
