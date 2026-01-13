# data_module/prepare.py
import pandas as pd
import torch
import joblib
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_text, TextVectorizer
from src.config import (
    RAW_DATA_PATH,
    DATA_DIR,
    TEST_SIZE,
    RANDOM_SEED,
    TRAIN_VECTORS_PATH,
    TEST_VECTORS_PATH,
    VECTORIZER_PATH
)

def prepare_data():
    """
    One-time data preparation step.

    - Reads raw CSV
    - Splits train/test
    - Cleans text
    - Fits vectorizer on train text
    - Saves vectorized tensors + vectorizer
    """

    if TRAIN_VECTORS_PATH.exists() and TEST_VECTORS_PATH.exists():
        print("Vectorized data already exists. Skipping preparation.")
        return

    print("Preparing data from raw CSV...")

    # --------------------------------------------------
    # 1. Load raw CSV
    # --------------------------------------------------
    df = pd.read_csv(RAW_DATA_PATH, encoding="latin-1")

    texts = df.iloc[:, 1].astype(str).tolist()
    labels = df.iloc[:, 0].map({"ham": 0, "spam": 1}).tolist()

    # --------------------------------------------------
    # 2. Train / test split
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=labels,
    )

    # --------------------------------------------------
    # 3. Clean text
    # --------------------------------------------------
    X_train = [clean_text(t) for t in X_train]
    X_test = [clean_text(t) for t in X_test]

    # --------------------------------------------------
    # 4. Fit vectorizer (TRAIN ONLY)
    # --------------------------------------------------
    vectorizer = TextVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # --------------------------------------------------
    # 5. Convert to tensors
    # --------------------------------------------------
    train_data = {
        "X": X_train_vec,
        "y": torch.tensor(y_train, dtype=torch.float32),
    }

    test_data = {
        "X": X_test_vec,
        "y": torch.tensor(y_test, dtype=torch.float32),
    }

    # --------------------------------------------------
    # 6. Save artifacts
    # --------------------------------------------------
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "artifacts").mkdir(exist_ok=True)

    torch.save(train_data, TRAIN_VECTORS_PATH)
    torch.save(test_data, TEST_VECTORS_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("Data preparation complete.")
    print(f"Train vectors → {TRAIN_VECTORS_PATH}")
    print(f"Test vectors  → {TEST_VECTORS_PATH}")
    print(f"Vectorizer    → {VECTORIZER_PATH}")