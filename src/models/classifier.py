# models/classifier.py
import torch
import torch.nn as nn


class SpamClassifier(nn.Module):
    """
    Logistic Regression classifier for spam detection.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear(x)
        probs = self.sigmoid(logits)
        return probs.squeeze(1)
