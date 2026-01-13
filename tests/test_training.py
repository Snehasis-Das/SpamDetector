# tests/test_training.py
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import SpamClassifier
from src import train_model


def test_training_loop_runs():
    X = torch.randn(20, 5)
    y = torch.randint(0, 2, (20,)).float()

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=4
    )

    model = SpamClassifier(input_dim=5)

    history = train_model(
        model=model,
        train_loader=loader,
        epochs=2,
        lr=1e-3,
        device="cpu"
    )

    assert "loss" in history
    assert len(history["loss"]) == 2
