# tests/test_dataloader.py

import torch
from src import get_dataloader


def test_dataloader_outputs_batches(tmp_path):
    # --------------------------------------------------
    # Create fake vectorized dataset
    # --------------------------------------------------
    X = torch.randn(8, 10)   # 8 samples, 10 features
    y = torch.randint(0, 2, (8,)).float()

    data = {"X": X, "y": y}

    vectors_path = tmp_path / "train_vectors.pt"
    torch.save(data, vectors_path)

    # --------------------------------------------------
    # Load DataLoader
    # --------------------------------------------------
    loader = get_dataloader(
        vectors_path,
        batch_size=4,
        device="cpu"
    )

    batch_X, batch_y = next(iter(loader))

    # --------------------------------------------------
    # Assertions
    # --------------------------------------------------
    assert isinstance(batch_X, torch.Tensor)
    assert isinstance(batch_y, torch.Tensor)

    assert batch_X.shape == (4, 10)
    assert batch_y.shape == (4,)
