# tests/test_evaluation.py
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import SpamClassifier
from src import evaluate_model


def test_evaluation_outputs_metrics():
    X = torch.randn(10, 5)
    y = torch.randint(0, 2, (10,)).float()

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=2
    )

    model = SpamClassifier(input_dim=5)

    metrics = evaluate_model(
        model=model,
        data_loader=loader,
        device="cpu"
    )

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "confusion_matrix" in metrics
    assert metrics["confusion_matrix"].shape == (2, 2)
