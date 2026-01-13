# models/io.py
import torch
from pathlib import Path
from typing import Tuple

from .classifier import SpamClassifier

def _to_path(path):
    """
    Internal helper to normalize path input.
    Accepts str or Path, returns Path.
    """
    if isinstance(path, Path):
        return path
    return Path(path)

def save_model(model: SpamClassifier, path) -> None:
    """
    Save model weights to disk.
    """
    path = _to_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(input_dim: int, path, device: str = "cpu") -> SpamClassifier:
    """
    Load a model if weights exist, otherwise create a new one.
    """
    
    path = _to_path(path)

    model = SpamClassifier(input_dim=input_dim)

    if path.exists():
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)

    model.to(device)
    model.eval()

    return model

@torch.no_grad()
def predict(
    model: SpamClassifier,
    X: torch.Tensor,
    threshold: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run inference on a batch.

    Returns:
    - probabilities
    - predicted labels
    """
    probs = model(X)
    preds = (probs >= threshold).int()
    return probs, preds
