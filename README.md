📩 Spam Detector (SMS Spam Classification)

A modular, end-to-end spam detection system built using PyTorch, focused on clean pipeline design, reproducibility, and correctness. The model is trained to detect SMS-style spam messages.

🔍 Overview

1. Task: Binary classification (Spam vs Ham)
2. Model: Linear classifier with sigmoid activation
3. Input: TF-IDF vectorized text
4. Output: Spam probability ∈ [0, 1]
5. Dataset: SMS Spam Collection(Kaggle)

The system is designed with strict separation between data preparation, training, evaluation, and inference to avoid data leakage.

⚙️ How It Works

1. Data Preparation:
    Clean raw text
    Split into train/test
    Fit vectorizer on training data
    Save vectorized tensors and vectorizer
2. Training:
    Load precomputed vectors
    Infer input dimensions
    Train model using binary cross-entropy loss
3. Evaluation:
    Evaluate on test vectors
    Report standard classification metrics
4. Prediction:
    Clean input text
    Vectorize using saved vectorizer
    Predict spam probability

▶️ Usage
User must first download the dataset .csv and put it in data/raw/

    we have used SMS Spam Collection from Kaggle.

Pipelines must be executed as Python modules from the project root.

    python -m pipelines.prepare_data
    python -m pipelines.train_model
    python -m pipelines.evaluate_model
    python -m pipelines.make_prediction

🧪 Testing

All core modules are unit tested using pytest.
Run tests from the project root:

    python -m pytest

Tests validate data preparation, dataset and dataloader behavior, model execution, training, and evaluation logic.

📁 Structure
src/        Core library (locked)
pipelines/  Executable workflows
data/       Datasets and saved artifacts
tests/      Unit tests (pytest)

✅ Notes

Feature extraction is performed once to prevent data leakage
Pipelines contain no machine learning logic
Model outputs probabilities; decision threshold can be tuned if required