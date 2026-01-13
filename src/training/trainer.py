# training/trainer.py
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from typing import Dict


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    epochs: int,
    lr: float,
    device: str = "cpu",
) -> Dict[str, list]:
    """
    Train a model using a DataLoader.

    Parameters
    ----------
    model : torch.nn.Module
        Model to train (already initialized or loaded).
    train_loader : DataLoader
        Training data loader.
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate.
    device : str
        Device to train on ("cpu" or "cuda").

    Returns
    -------
    history : dict
        Training loss history.
    """

    model.to(device)
    model.train()

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"loss": []}

    for epoch in range(epochs):
        epoch_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            preds = model(batch_X)
            loss = criterion(preds, batch_y)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        history["loss"].append(avg_loss)

        print(f"[Epoch {epoch + 1}/{epochs}] Loss: {avg_loss:.4f}")

    return history
