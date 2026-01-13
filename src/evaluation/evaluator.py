# evaluation/evaluator.py
import torch
from torch.utils.data import DataLoader
from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: str = "cpu",
    threshold: float = 0.5,
) -> Dict[str, object]:
    """
    Evaluate a trained model on a dataset.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model.
    data_loader : DataLoader
        DataLoader for evaluation data.
    device : str
        Device to run evaluation on.
    threshold : float
        Probability threshold for binary classification.

    Returns
    -------
    metrics : dict
        Dictionary containing evaluation metrics.
    """

    model.to(device)
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []

    for batch_X, batch_y in data_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        probs = model(batch_X)
        preds = (probs >= threshold).int()

        all_probs.extend(probs.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch_y.cpu().tolist())

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds),
        "recall": recall_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds),
        "confusion_matrix": confusion_matrix(all_labels, all_preds),
    }

    return metrics
