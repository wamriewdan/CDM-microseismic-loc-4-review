import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

def training(
    model,
    training_dataloader: DataLoader,
    testing_dataloader: DataLoader,   # validation loader
    optimizer: torch.optim.Optimizer,
    criterion,
    device: torch.device,
    n_epochs: int = 20,
    base_dir: str = "checkpoint",
    patience: int = 10,
    min_delta: float = 1e-4,
):
    """
    Train `model` with early stopping and checkpointing (no TensorBoard).

    Saves:
      - {base_dir}/best_model.pth
      - {base_dir}/best_optimizer.pth
      - {base_dir}/losses.txt  (tab-separated: epoch, train_loss, val_loss)

    Returns:
      np.ndarray: per-epoch training losses
      np.ndarray: per-epoch validation losses
    """
    # Automatically determine the experiment version
    def get_next_version(base_dir):
        if not os.path.exists(base_dir):
            os.makedirs(base_dir)
        existing_versions = [d for d in os.listdir(base_dir) if d.startswith("v")]
        if not existing_versions:
            return "v1"
        else:
            existing_versions = sorted([int(d[1:]) for d in existing_versions])
            next_version = existing_versions[-1] + 1
            return f"v{next_version}"

    # Determine the next experiment version and create directories
    experiment_version = get_next_version(base_dir)
    experiment_dir = os.path.join(base_dir, experiment_version)
    os.makedirs(experiment_dir, exist_ok=True)

    loss_file_path = os.path.join(experiment_dir, "losses.txt")
    best_model_path = os.path.join(experiment_dir, "best_model.pth")
    best_optimizer_path = os.path.join(experiment_dir, "best_optimizer.pth")

    # init loss log file
    if not os.path.isfile(loss_file_path):
        with open(loss_file_path, "w") as f:
            f.write("epoch\ttrain_loss\tval_loss\n")

    model.to(device)
    best_val_loss = float("inf")
    no_improvement = 0
    train_hist, val_hist = [], []

    for epoch in range(1, n_epochs + 1):
        # ---------- Train ----------
        model.train()
        train_sum, train_count = 0.0, 0
        for data, labels in tqdm(training_dataloader, desc=f"Epoch {epoch}/{n_epochs} [train]", leave=False):
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            bs = data.size(0)
            train_sum += loss.item() * bs
            train_count += bs

        train_loss = train_sum / max(train_count, 1)

        # ---------- Validate ----------
        model.eval()
        val_sum, val_count = 0.0, 0
        with torch.inference_mode():
            for data, labels in tqdm(testing_dataloader, desc=f"Epoch {epoch}/{n_epochs} [val]", leave=False):
                data, labels = data.to(device), labels.to(device)
                outputs = model(data)
                loss = criterion(outputs, labels)

                bs = data.size(0)
                val_sum += loss.item() * bs
                val_count += bs

        val_loss = val_sum / max(val_count, 1)

        train_hist.append(train_loss)
        val_hist.append(val_loss)

        # log to file
        with open(loss_file_path, "a") as f:
            f.write(f"{epoch}\t{train_loss:.6f}\t{val_loss:.6f}\n")

        # early stopping + checkpoint
        if (best_val_loss - val_loss) > float(min_delta):
            best_val_loss = val_loss
            no_improvement = 0
            torch.save(model.state_dict(), best_model_path)
            torch.save(optimizer.state_dict(), best_optimizer_path)
        else:
            no_improvement += 1
            if no_improvement >= patience:
                print(f"Early stopping at epoch {epoch}. Best val loss: {best_val_loss:.6f}")
                break

        tqdm.write(
            f"Epoch {epoch}/{n_epochs} | train: {train_loss:.6f} | val: {val_loss:.6f} | best: {best_val_loss:.6f}"
        )

    print(f"Training finished. Best validation loss: {best_val_loss:.6f}")
    return np.array(train_hist), np.array(val_hist)


def compute_label_stats(loader, device):
    s = torch.zeros(3, device=device)
    s2 = torch.zeros(3, device=device)
    n = 0
    for x, y in loader:
        y = y.to(device).float()
        s  += y.sum(0)
        s2 += (y**2).sum(0)
        n  += y.size(0)
    mu  = s / n
    var = s2 / n - mu**2
    std = torch.clamp(var, 1e-12).sqrt()
    return mu.detach(), std.detach()

class ZNormLoss(torch.nn.Module):
    """Wrap any pointwise loss to operate on z-scored targets/preds."""
    def __init__(self, base_loss, mu, std):
        super().__init__()
        self.base = base_loss
        self.mu = mu
        self.std = std
    def forward(self, pred, target):
        pred_n = (pred - self.mu) / self.std
        targ_n = (target - self.mu) / self.std
        return self.base(pred_n, targ_n)
    
