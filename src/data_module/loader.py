# data_module/loader.py
from torch.utils.data import DataLoader
from .dataset import VectorDataset

def get_dataloader(
    vectors_path,
    batch_size: int,
    device: str = "cpu",
    shuffle: bool = True
):
    """
    Public data access API.

    User provides:
    - path to vectorized data (.pt file)
    - batch size
    - device

    User receives:
    - PyTorch DataLoader yielding (X, y) tensors
    """

    dataset = VectorDataset(vectors_path)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )
