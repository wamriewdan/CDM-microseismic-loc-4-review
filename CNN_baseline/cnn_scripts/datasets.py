
import torch
from torch.utils.data import Dataset, DataLoader, random_split

class SimpleTrainDataset(Dataset):
    """
    Loads:
      {
        'train_features': <Tensor or ndarray> [N, ...],
        'train_labels'  : <Tensor or ndarray> [N, 3] (or your label shape)
      }
    Returns (features, labels) exactly as saved (no permutes / rescaling).
    """
    def __init__(self, training_data_path: str):
        data = torch.load(training_data_path, map_location="cpu", weights_only=True)
        if "train_features" not in data or "train_labels" not in data:
            raise KeyError("Expected keys 'train_features' and 'train_labels' in the file.")

        feats, labs = data["train_features"], data["train_labels"]

        # Convert numpy arrays to tensors (preserves shape). If already tensors, keep dtype/shape.
        if not isinstance(feats, torch.Tensor):
            feats = torch.as_tensor(feats)
        if not isinstance(labs, torch.Tensor):
            labs = torch.as_tensor(labs)

        if feats.shape[0] != labs.shape[0]:
            raise ValueError(f"Features/labels size mismatch: {feats.shape[0]} vs {labs.shape[0]}")

        self.features = feats
        self.labels   = labs

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        # Return exactly as stored; no dtype or shape changes
        return self.features[idx], self.labels[idx]


def build_train_val_loaders(
    training_data_path: str,
    batch_size: int = 32,
    val_split: float = 0.2,
    shuffle_train: bool = True,
    seed: int = 42,
    num_workers: int = 0,    # 0 is safest in notebooks
    pin_memory: bool = True,
):
    """
    Create training and validation DataLoaders from a single training .pt file.
    No normalization or shape changes are applied.
    """
    dataset = SimpleTrainDataset(training_data_path)

    n_total = len(dataset)
    n_val   = int(round(val_split * n_total))
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(seed)

    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=g)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


class SimpleTestDataset(Dataset):
    """
    Loads a test .pt file saved like:
      {
        'test_features': ... [N, ...],
        'test_labels'  : ... [N, 3],
        'train_labels_min': [3],
        'train_labels_max': [3],
        # (optional) 'test_waveforms', 'test_indices'
      }
    Returns (features, labels) exactly as stored (no normalization/permutes).
    """
    def __init__(self, test_data_path: str):
        data = torch.load(test_data_path, map_location="cpu", weights_only=True)

        # Required
        feats = data["test_features"]
        labs  = data["test_labels"]

        # Convert numpy -> torch if needed (preserve shapes/dtypes)
        if not isinstance(feats, torch.Tensor):
            feats = torch.as_tensor(feats)
        if not isinstance(labs, torch.Tensor):
            labs = torch.as_tensor(labs)

        if feats.shape[0] != labs.shape[0]:
            raise ValueError(f"Features/labels size mismatch: {feats.shape[0]} vs {labs.shape[0]}")

        self.features = feats
        self.labels   = labs

        # Expose scaling metadata for inverse transform (if present)
        self.train_labels_min = None
        self.train_labels_max = None
        if "train_labels_min" in data:
            tmin = data["train_labels_min"]
            self.train_labels_min = tmin if isinstance(tmin, torch.Tensor) else torch.as_tensor(tmin)
        if "train_labels_max" in data:
            tmax = data["train_labels_max"]
            self.train_labels_max = tmax if isinstance(tmax, torch.Tensor) else torch.as_tensor(tmax)

        # (Optional) keep references in case you need them later
        self.test_waveforms = data.get("test_waveforms", None)
        self.test_indices   = data.get("test_indices",   None)

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def build_test_loader(
    test_data_path: str,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,     # 0 is safest in notebooks
    pin_memory: bool = True,
) -> DataLoader:
    dataset = SimpleTestDataset(test_data_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
