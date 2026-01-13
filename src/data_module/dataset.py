# data_module/dataset.py

import torch
from torch.utils.data import Dataset


class VectorDataset(Dataset):
    """
    Dataset that loads precomputed vectorized data.
    """

    def __init__(self, vectors_path):
        """
        vectors_path: path to .pt file created by prepare_data
        """
        data = torch.load(vectors_path)

        self.X = data["X"]
        self.y = data["y"]

        if len(self.X) != len(self.y):
            raise ValueError("Feature and label size mismatch")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
