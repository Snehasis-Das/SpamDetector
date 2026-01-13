# __init__.py
"""
Public API for the Spam Detection project.
"""

# ------------------
# Data
# ------------------
from .data_module import prepare_data, get_dataloader

# ------------------
# Preprocessing
# ------------------
from .preprocessing import clean_text, TextVectorizer

# ------------------
# Model
# ------------------
from .models import (
    SpamClassifier,
    load_model,
    save_model,
    predict,
)

# ------------------
# Training & Evaluation
# ------------------
from .training import train_model
from .evaluation import evaluate_model
