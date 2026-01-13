# pipelines/evaluate_model.py

import torch

from src.config import TEST_VECTORS_PATH
from src import get_dataloader
from src import load_model
from src import evaluate_model


MODEL_PATH = "data/artifacts/model.pt"


def main():
    # --------------------------------------------------
    # Load vectorized test data
    # --------------------------------------------------
    test_loader = get_dataloader(
        TEST_VECTORS_PATH,
        batch_size=64,
        shuffle=False,
    )

    # --------------------------------------------------
    # Infer input dimension
    # --------------------------------------------------
    sample_X, _ = next(iter(test_loader))
    input_dim = sample_X.shape[1]

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------
    model = load_model(
        input_dim=input_dim,
        path=MODEL_PATH,
        device="cpu",
    )

    # --------------------------------------------------
    # Evaluate
    # --------------------------------------------------
    metrics = evaluate_model(
        model=model,
        data_loader=test_loader,
        device="cpu",
    )

    print("Evaluation results:")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
