# config.py
from pathlib import Path

DATA_DIR = Path("data")

RAW_DATA_PATH = DATA_DIR / "raw" / "spam_or_ham.csv"
TRAIN_VECTORS_PATH = DATA_DIR / "train_vectors.pt"
TEST_VECTORS_PATH = DATA_DIR / "test_vectors.pt"
VECTORIZER_PATH = DATA_DIR / "artifacts" / "vectorizer.pkl"

TEST_SIZE = 0.2
RANDOM_SEED = 42
