# tests/test_prepare_data.py

import torch
import joblib

from src import prepare_data
from src.config import (
    TRAIN_VECTORS_PATH,
    TEST_VECTORS_PATH,
    VECTORIZER_PATH,
)


def test_prepare_data_creates_vectorized_artifacts():
    # --------------------------------------------------
    # Cleanup existing artifacts (idempotent test)
    # --------------------------------------------------
    if TRAIN_VECTORS_PATH.exists():
        TRAIN_VECTORS_PATH.unlink()

    if TEST_VECTORS_PATH.exists():
        TEST_VECTORS_PATH.unlink()

    if VECTORIZER_PATH.exists():
        VECTORIZER_PATH.unlink()

    # --------------------------------------------------
    # Run data preparation
    # --------------------------------------------------
    prepare_data()

    # --------------------------------------------------
    # Assertions: artifacts exist
    # --------------------------------------------------
    assert TRAIN_VECTORS_PATH.exists()
    assert TEST_VECTORS_PATH.exists()
    assert VECTORIZER_PATH.exists()

    # --------------------------------------------------
    # Assertions: vector data integrity
    # --------------------------------------------------
    train_data = torch.load(TRAIN_VECTORS_PATH)
    test_data = torch.load(TEST_VECTORS_PATH)

    assert "X" in train_data and "y" in train_data
    assert "X" in test_data and "y" in test_data

    assert train_data["X"].shape[0] == train_data["y"].shape[0]
    assert test_data["X"].shape[0] == test_data["y"].shape[0]

    # --------------------------------------------------
    # Assertions: vectorizer sanity
    # --------------------------------------------------
    vectorizer = joblib.load(VECTORIZER_PATH)
    assert hasattr(vectorizer, "transform")
