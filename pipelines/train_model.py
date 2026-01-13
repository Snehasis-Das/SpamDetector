# pipelines/train_model.py

import torch

from src.config import TRAIN_VECTORS_PATH
from src import get_dataloader
from src import load_model, save_model
from src import train_model


MODEL_PATH = "data/artifacts/model.pt"


def main():
    # --------------------------------------------------
    # Load vectorized training data
    # --------------------------------------------------
    train_loader = get_dataloader(
        TRAIN_VECTORS_PATH,
        batch_size=32,
        shuffle=True,
    )

    # --------------------------------------------------
    # Infer input dimension
    # --------------------------------------------------
    sample_X, _ = next(iter(train_loader))
    input_dim = sample_X.shape[1]

    # --------------------------------------------------
    # Load or create model
    # --------------------------------------------------
    model = load_model(
        input_dim=input_dim,
        path=MODEL_PATH,
        device="cpu",
    )

    # --------------------------------------------------
    # Train
    # --------------------------------------------------
    train_model(
        model=model,
        train_loader=train_loader,
        epochs=100,
        lr=1e-3,
        device="cpu",
    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------
    save_model(model, MODEL_PATH)

    print("Training pipeline finished.")


if __name__ == "__main__":
    main()
