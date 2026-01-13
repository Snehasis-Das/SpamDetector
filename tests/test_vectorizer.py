import torch
import pytest
from src import TextVectorizer


def test_fit_transform_shape():
    texts = [
        "free win money",
        "hello how are you",
        "win <num> now"
    ]

    vectorizer = TextVectorizer(max_features=10)
    X = vectorizer.fit_transform(texts)

    assert isinstance(X, torch.Tensor)
    assert X.shape[0] == len(texts)
    assert X.shape[1] <= 10


def test_transform_requires_fit():
    vectorizer = TextVectorizer()

    with pytest.raises(RuntimeError):
        vectorizer.transform(["hello world"])


def test_empty_fit_fails():
    vectorizer = TextVectorizer()

    with pytest.raises(ValueError):
        vectorizer.fit([])
