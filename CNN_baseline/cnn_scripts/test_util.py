import torch
from torch.utils.data import Dataset, DataLoader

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
        data = torch.load(test_data_path, map_location="cpu")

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


# Load Model after training
def load_model(model, checkpoint_dir, device='cuda'):
    """
    Load the best model and optimizer states from the checkpoint directory.

    Parameters:
    - model: The model to load the weights into.
    - checkpoint_dir: Directory where the model and optimizer checkpoints are stored.
    - device: Device to map the tensors to ('cuda' or 'cpu').

    Returns:
    - model: Model with the loaded weights.
    """
    import os
    import torch

    # Define paths for best model and optimizer
    best_model_path = os.path.join(checkpoint_dir, "best_model.pth")

    # Check if the checkpoint files exist
    if not os.path.isfile(best_model_path): #or not os.path.isfile(best_optimizer_path):
        raise FileNotFoundError(f"Checkpoint files not found in {checkpoint_dir}. Please ensure that training has completed and saved the best model and optimizer states.")

    # Load model state dictionary
    print(f"Loading best model weights from: {best_model_path}")
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))

    # Move model to the appropriate device
    model = model.to(device)

    return model


def load_training_and_validation_losses(filepath):
    import numpy as np
    
    losses = np.loadtxt(filepath, skiprows=1)
    return losses[:, 1], losses[:, 2]


def plot_training_and_validation_loss(training_loss, test_loss, figsize=(8, 6), dpi=100, logscale=False, ylim=None, save=False, savedir='./'):
    import os
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(training_loss, 'b-', linewidth=2, label='Training loss')
    plt.plot(test_loss, 'r-.', linewidth=2, label='Validation loss')
    if logscale:
        plt.semilogy()
        plt.ylabel('Loss (log scale)', fontsize=12)
    else:
        plt.ylabel('Loss', fontsize=12)
        plt.ylim(ylim)
    plt.title('Training and Validation Loss', fontsize=15, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    # plt.xticks(N, fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(fontsize=12)
    if save:
        plt.savefig(os.path.join(savedir,'Training and Validation Loss.png'), dpi=800, bbox_inches='tight')
    plt.show()
    
    
def minmax_inverse_columns(X_scaled: torch.Tensor,
                           data_min: torch.Tensor,
                           data_max: torch.Tensor,
                           feature_range=(0.0, 1.0)):
    """
    Inverse of column-wise MinMax scaling.

    Args:
        X_scaled: [N, D] scaled tensor.
        data_min, data_max: [1, D] mins/maxs from fitting.
        feature_range: (a, b) used during scaling.

    Returns:
        X: recovered original-scale [N, D].
    """
    X_scaled = X_scaled.float()
    a, b = feature_range
    a = torch.as_tensor(a, dtype=X_scaled.dtype, device=X_scaled.device)
    b = torch.as_tensor(b, dtype=X_scaled.dtype, device=X_scaled.device)

    data_min = data_min.to(device=X_scaled.device, dtype=X_scaled.dtype)
    data_max = data_max.to(device=X_scaled.device, dtype=X_scaled.dtype)
    denom = (data_max - data_min).clamp_min(1e-12)

    X01 = (X_scaled - a) / (b - a)
    X = X01 * denom + data_min
    return X


import torch

@torch.no_grad()
def evaluate_model(model, dataloader, mean=None, std=None, device='cuda' if torch.cuda.is_available else 'cpu', axis_names=("X", "Y", "Z")):
    """
    Evaluate a trained regression model on `dataloader` and return per-axis metrics.
    Returns MAE, STD (population std, ddof=0), and R² for each coordinate axis.

    Expects batches of either:
      - (features, labels), or
      - (features, waveforms, labels)
    where labels have shape [B, 3] = (X, Y, Z).

    Returns:
      metrics: {
        'mae': {'X': float, 'Y': float, 'Z': float},
        'std': {'X': float, 'Y': float, 'Z': float},
        'r2' : {'X': float, 'Y': float, 'Z': float}
      }
    """
    model.eval()
    ys, yhs = [], []

    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            if len(batch) == 3:
                x, _, y = batch
            elif len(batch) == 2:
                x, y = batch
            else:
                raise ValueError("Batch must be (x,y) or (x,w,y).")
        else:
            raise ValueError("Unexpected batch type.")

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        y_hat = model(x)
        y_hat_m = y_hat * std + mean if (mean is not None and std is not None) else y_hat

        ys.append(y.detach().cpu())
        yhs.append(y_hat_m.detach().cpu())

    if not ys:
        raise ValueError("Dataloader produced no batches.")
    test_ds = dataloader.dataset
    ymin, ymax = test_ds.train_labels_min, test_ds.train_labels_max
    
    y_true = torch.cat(ys, dim=0).float()   # [N, 3]
    y_pred = torch.cat(yhs, dim=0).float()  # [N, 3]
    y_pred = minmax_inverse_columns(y_pred, data_min=ymin, data_max=ymax)

    # Errors
    err = y_true - y_pred                    # [N, 3]

    # MAE per axis
    mae = torch.mean(torch.abs(err), dim=0)  # [3]

    # STD per axis (population std to match np.std default ddof=0)
    std = torch.std(err, dim=0, unbiased=False)  # [3]

    # R² per axis: 1 - SS_res / SS_tot
    ss_res = torch.sum(err ** 2, dim=0)                 # [3]
    y_mean = torch.mean(y_true, dim=0)                  # [3]
    ss_tot = torch.sum((y_true - y_mean) ** 2, dim=0)   # [3]

    # Handle zero-variance targets gracefully
    r2 = torch.ones_like(ss_res)
    mask = ss_tot > 0
    r2[mask] = 1.0 - (ss_res[mask] / ss_tot[mask])
    r2[~mask] = torch.where(ss_res[~mask] == 0, torch.ones_like(ss_res[~mask]), torch.zeros_like(ss_res[~mask]))

    # Pack results as floats with axis names
    metrics = {
        "mae": {axis_names[i]: float(mae[i]) for i in range(mae.numel())},
        "std": {axis_names[i]: float(std[i]) for i in range(std.numel())},
        "r2" : {axis_names[i]: float(r2[i]) for i in range(r2.numel())},
    }
    return metrics, y_true, y_pred

import os
def get_current_version_dir(base_dir):
    """
    Returns the directory path of the current (latest) version under base_dir.
    For example, if v1, v2, v3 exist, it returns base_dir/v3.
    """
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Base directory {base_dir} does not exist.")

    existing_versions = [d for d in os.listdir(base_dir) if d.startswith("v") and d[1:].isdigit()]
    if not existing_versions:
        raise FileNotFoundError("No version directories found in the base directory.")

    version_nums = sorted([int(d[1:]) for d in existing_versions])
    current_version = version_nums[-1]
    return os.path.join(base_dir, f"v{current_version}")


@torch.no_grad()
def evaluate_sensitivity(
    model,
    X_levels: torch.Tensor,          # [L, N, 3, 69, 620]
    y_true: torch.Tensor,            # [N, 3] or [L, N, 3]
    device: torch.device,
    y_min: torch.Tensor | None = None,   # optional for inverse min-max to meters
    y_max: torch.Tensor | None = None,
    batch_size: int = 64,
    axis_names=("X","Y","Z"),
):
    assert X_levels.ndim == 5, f"X_levels must be [L,N,3,69,620], got {X_levels.shape}"
    L, N = X_levels.shape[:2]
    model.eval()

    # Broadcast labels per level if needed
    if y_true.ndim == 2:       # [N,3]
        y_levels = y_true.unsqueeze(0).expand(L, -1, -1).contiguous()
    elif y_true.ndim == 3:     # [L,N,3]
        y_levels = y_true
        assert y_levels.shape[:2] == (L, N)
    else:
        raise ValueError(f"y_true must be [N,3] or [L,N,3], got {y_true.shape}")

    # Optional inverse min–max
    if (y_min is not None) and (y_max is not None):
        y_min = torch.as_tensor(y_min).view(1, 1, -1).float()
        y_max = torch.as_tensor(y_max).view(1, 1, -1).float()
        def inv_minmax(y_scaled): return y_scaled * (y_max - y_min) + y_min
    else:
        inv_minmax = lambda t: t

    results = []
    for l in range(L):
        preds = []
        for i in range(0, N, batch_size):
            xb = X_levels[l, i:i+batch_size].to(device, non_blocking=True).float()
            yb = model(xb).detach().cpu().float()
            preds.append(yb)
        y_pred = torch.cat(preds, dim=0)            # [N,3]

        # Align units for metrics
        y_eval_pred = inv_minmax(y_pred)            # meters if y_min/y_max provided
        y_eval_true = y_levels[l].float()           # [N,3]

        # Errors per sample/axis
        err = y_eval_true - y_eval_pred             # [N,3]

        # Per-axis metrics
        mae = err.abs().mean(dim=0)                 # [3]
        std = err.std(dim=0, unbiased=False)        # [3]
        ss_res = (err**2).sum(dim=0)
        y_mean = y_eval_true.mean(dim=0)
        ss_tot = ((y_eval_true - y_mean)**2).sum(dim=0)

        
        # Safe R^2 per axis, no boolean indexing:
        r2 = torch.where(
            ss_tot > 0,
            1.0 - (ss_res / ss_tot),
            torch.where(ss_res == 0, torch.ones_like(ss_res), torch.zeros_like(ss_res))
        )  # -> [3]

        # r2 = torch.ones_like(ss_res)
        # mask = ss_tot > 0
        # r2[mask] = 1.0 - ss_res[mask] / ss_tot[mask]
        # r2[~mask] = torch.where(ss_res[~mask] == 0, torch.ones_like(ss_res[~mask]), torch.zeros_like(ss_res[~mask]))

        # Euclidean distance per sample and its summary
        dists = torch.linalg.norm(err, dim=1)       # [N]
        dist_mean = dists.mean().item()
        dist_std  = dists.std(unbiased=False).item()

        def to_axis_dict(vec, names=("X","Y","Z")):
            vals = vec.detach().cpu().view(-1).tolist()   # force 1-D list
            return dict(zip(names[:len(vals)], vals))

        results.append({
            "mae":   to_axis_dict(mae, axis_names),
            "std":   to_axis_dict(std, axis_names),
            "r2":    to_axis_dict(r2,  axis_names),
            "euclid": {
                "mean": float(dists.mean().item()),
                "std":  float(dists.std(unbiased=False).item()),
                "per_sample": dists.detach().cpu().tolist(),
            },
        })

    return results

def results_to_tensors(results, axis_order=("X","Y","Z"), device="cpu"):
    L = len(results)
    mae = torch.stack([
        torch.tensor([results[l]["MAE"][ax] for ax in axis_order], dtype=torch.float32)
        for l in range(L)
    ]).to(device)   # [L, 3]

    std = torch.stack([
        torch.tensor([results[l]["STD"][ax] for ax in axis_order], dtype=torch.float32)
        for l in range(L)
    ]).to(device)   # [L, 3]

    r2 = torch.stack([
        torch.tensor([results[l]["R2"][ax] for ax in axis_order], dtype=torch.float32)
        for l in range(L)
    ]).to(device)   # [L, 3]

    dists_list = [torch.tensor(results[l]["DISTS"], dtype=torch.float32, device=device) for l in range(L)]
    # If each level has same N, stack to [L, N]; otherwise keep list of [N_l]
    if len(set(t.numel() for t in dists_list)) == 1:
        dists = torch.stack(dists_list, dim=0)  # [L, N]
    else:
        dists = dists_list

    return mae, std, r2, dists
