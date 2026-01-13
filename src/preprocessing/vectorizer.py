from typing import List
import torch
from sklearn.feature_extraction.text import TfidfVectorizer


class TextVectorizer:
    """
    TF-IDF based text vectorizer.

    Responsible for:
    - Fitting TF-IDF on training text
    - Converting text to torch tensors
    """

    def __init__(self, max_features: int = 5000):
        """
        Parameters
        ----------
        max_features : int
            Maximum vocabulary size.
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 1)  # unigrams only
        )
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        """
        Learn vocabulary and IDF from training texts.
        """
        if not texts:
            raise ValueError("Cannot fit vectorizer on empty text list")

        self.vectorizer.fit(texts)
        self._fitted = True

    def transform(self, texts: List[str]) -> torch.Tensor:
        """
        Transform text to TF-IDF tensor.
        """
        if not self._fitted:
            raise RuntimeError("Vectorizer must be fitted before calling transform")

        X = self.vectorizer.transform(texts)

        # Convert sparse matrix → dense torch tensor
        return torch.tensor(X.toarray(), dtype=torch.float32)

    def fit_transform(self, texts: List[str]) -> torch.Tensor:
        """
        Fit vectorizer and transform texts in one step.
        """
        self.fit(texts)
        return self.transform(texts)
