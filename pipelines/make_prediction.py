# pipelines/predict.py

import torch
import joblib

from src.config import VECTORIZER_PATH
from src import clean_text
from src import load_model, predict


MODEL_PATH = "data/artifacts/model.pt"


def main():
    # --------------------------------------------------
    # Read input
    # --------------------------------------------------
    text = input("Enter message: ")

    # --------------------------------------------------
    # Clean + vectorize
    # --------------------------------------------------
    vectorizer = joblib.load(VECTORIZER_PATH)
    clean = clean_text(text)
    X = vectorizer.transform([clean])

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------
    input_dim = X.shape[1]
    model = load_model(
        input_dim=input_dim,
        path=MODEL_PATH,
        device="cpu",
    )

    # --------------------------------------------------
    # Predict
    # --------------------------------------------------
    probs, preds = predict(model, X)

    label = "SPAM" if preds.item() == 1 else "HAM"
    confidence = probs.item()

    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
