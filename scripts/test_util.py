import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, r2_score

def plot_generated_heatmaps_2C_diff_test(ground_truth, condition, predictions, ncols, nrows, figsize=(10, 12), dpi=300, cmap='jet', clip=95, fontsize=12, savefig=False, save_path='./', save_name='generated_vs_groundtruth_heatmaps_and_residuals.jpg'):
    """
    Improved function to ensure colorbars are placed adjacent to the respective plots 
    without overlapping.
    """
    # Convert tensors to numpy if needed
    if isinstance(predictions, torch.Tensor):
        preds = predictions.detach().cpu().numpy()
    else:
        preds = predictions

    if isinstance(ground_truth, torch.Tensor):
        heatmaps = ground_truth.detach().cpu().numpy()
    else:
        heatmaps = ground_truth

    if isinstance(condition, torch.Tensor):
        waveforms = condition.detach().cpu().numpy()
    else:
        waveforms = condition

    diffs = preds - heatmaps
    # diffs_norm = (diffs - diffs.mean()) / diffs.std()
    
    print(f'heatmaps shape: {heatmaps.shape}, waveforms shape: {waveforms.shape}')
    
    # Create figure and subplots
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, dpi=dpi)

    # Adjust layout to leave space for colorbars
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    
    # Plot images and ensure colorbars are properly placed
    for i in range(nrows):
        vm = np.percentile(waveforms[i], clip)
        axes[i, 0].imshow(waveforms[i].T, cmap='gray', aspect='auto', vmin=-vm, vmax=vm)  # Condition
        axes[i, 0].axis('off')
        # Add component separators
        for x in [69, 138]:
            axes[i, 0].axvline(x - 0.5, color='yellow', linewidth=0.2)

        # Add component labels manually
        x_locs = [34.5, 103.5, 172.5]
        labels = ['X', 'Y', 'Z']
        for xpos, label in zip(x_locs, labels):
            axes[i, 0].text(xpos, waveforms[i].shape[1] + 5, label, fontsize=(fontsize-3),
                    ha='center', va='top', color='black')

        axes[i, 1].imshow(heatmaps[i, 0], cmap=cmap)  # Ground truth (xz)
        axes[i, 1].axis('off')

        axes[i, 2].imshow(preds[i, 0], cmap=cmap)  # First channel (xz)
        axes[i, 2].axis('off')

        axes[i, 3].imshow(diffs[i, 0], cmap='hot', vmin=-1, vmax=1)  # First channel (xz)
        axes[i, 3].axis('off')
        
        axes[i, 4].imshow(heatmaps[i, 1], cmap=cmap)  # Ground truth (yz)
        axes[i, 4].axis('off')

        axes[i, 5].imshow(preds[i, 1], cmap=cmap)  # Second channel (yz)
        axes[i, 5].axis('off')
        
        im = axes[i, 6].imshow(diffs[i, 1], cmap='hot', vmin=-1, vmax=1)  # Second channel (yz)
        axes[i, 6].axis('off')

        # Add colorbar adjacent to the plot
        cbar_ax = fig.add_axes([axes[i, 6].get_position().x1 + 0.01,  # Position right of the plot
                                axes[i, 6].get_position().y0,
                                0.01,  # Width of colorbar
                                axes[i, 6].get_position().height])  # Height same as the plot
        fig.colorbar(im, cax=cbar_ax)

    # Add labels
    axes[0, 0].set_title('Condition', fontsize=fontsize, fontweight='bold')
    axes[0, 1].set_title('xz-GT',     fontsize=fontsize, fontweight='bold')
    axes[0, 2].set_title('xz-Pred',   fontsize=fontsize, fontweight='bold')
    axes[0, 3].set_title('xz-Diff',   fontsize=fontsize, fontweight='bold')
    axes[0, 4].set_title('yz-GT',     fontsize=fontsize, fontweight='bold')
    axes[0, 5].set_title('yz-Pred',   fontsize=fontsize, fontweight='bold')
    axes[0, 6].set_title('yz-Diff',   fontsize=fontsize, fontweight='bold')

    # Save the figure if required
    if savefig:
        plt.savefig(os.path.join(save_path, save_name), bbox_inches='tight', dpi=dpi)

    plt.show()

def subpixel_peak_offset(v_prev, v_center, v_next):
    """
    Estimate the subpixel offset of a Gaussian-like peak using 
    logarithmic interpolation of three adjacent samples.
    
    This method is commonly used for subpixel refinement in 
    localization tasks, e.g. finding the true peak of a 
    discrete Gaussian or soft-argmax.

    Parameters
    ----------
    v_prev : float
        Value of the neighbor pixel before the peak (e.g. left or top).
    v_center : float
        Value at the peak pixel.
    v_next : float
        Value of the neighbor pixel after the peak (e.g. right or bottom).

    Returns
    -------
    float
        Subpixel offset (delta) relative to the center pixel.
        - If delta > 0 → the true peak is shifted towards the 'next' pixel.
        - If delta < 0 → the true peak is shifted towards the 'previous' pixel.
        - If delta = 0 → the peak is exactly at the center pixel.

    Notes
    -----
    - The offset is computed using the log-ratio of neighbors:
      
      delta = 0.5 * (log(v_prev) - log(v_next)) /
                      (log(v_prev) - 2*log(v_center) + log(v_next))
    
    - A small epsilon is added to avoid log(0).
    - Works best when the values come from a smooth, Gaussian-like distribution.
    """
    # Avoid log(0) by clamping to a small epsilon
    v_prev, v_center, v_next = max(v_prev, 1e-12), max(v_center, 1e-12), max(v_next, 1e-12)

    # Subpixel offset estimation based on log-parabolic fitting
    return 0.5 * (np.log(v_prev) - np.log(v_next)) / (
        np.log(v_prev) - 2 * np.log(v_center) + np.log(v_next) + 1e-12
    )


def get_coordinates_from_heatmap(
    heatmap, grid_size=32, padding=0.1, 
    coord_min=(1000, 1000), coord_max=(6500, 6500)
):
    """
    Invert a 2D Gaussian heatmap to recover the original real-world coordinates,
    refining the peak location to subpixel accuracy.
    
    This function is the inverse of `create_gaussian_heatmap()`. 
    It detects the maximum peak in the heatmap, refines its position using
    subpixel interpolation, and maps it back to the original coordinate system.

    Parameters
    ----------
    heatmap : np.ndarray
        2D array (grid_size x grid_size) representing the Gaussian heatmap.
    grid_size : int, optional
        Size of the heatmap grid (must match the one used during generation).
    padding : float, optional
        Padding fraction (0 to 0.5) used in the forward mapping. Ensures
        that the peak was kept away from the edges.
    coord_min : tuple of float, optional
        (min_a, min_b) defining the minimum range of the original real-world coordinates.
    coord_max : tuple of float, optional
        (max_a, max_b) defining the maximum range of the original real-world coordinates.

    Returns
    -------
    coord_a : float
        Recovered real-world coordinate corresponding to the first axis (e.g. x or y).
    coord_b : float
        Recovered real-world coordinate corresponding to the second axis (e.g. y or z).

    Notes
    -----
    - The function performs **subpixel refinement** by analyzing the 
      log-ratio of the peak’s neighboring pixels.
    - This allows exact recovery of the original real-world coordinates
      even when the Gaussian peak was located between grid cells.
    - If the peak is exactly on a grid cell (integer pixel), the offset is zero.
    - Padding, normalization, and coordinate scaling must match the forward mapping.

    Example
    -------
    >>> # Forward: create a heatmap from real coordinates
    >>> heatmap = create_gaussian_heatmap(3200, 4500, grid_size=128, sigma=2.0, padding=0.2)
    >>> 
    >>> # Inverse: recover the original coordinates
    >>> x_rec, y_rec = invert_gaussian_heatmap_subpixel(heatmap, grid_size=128, padding=0.2)
    >>> print(x_rec, y_rec)
    3200.0 4500.0  # matches original
    """
    
    # 1. Find the maximum pixel index in the heatmap
    peak_idx = np.argmax(heatmap)
    peak_row, peak_col = np.unravel_index(peak_idx, heatmap.shape)

    # Helper to safely get neighbor values (fallback to center if out of bounds)
    def safe_val(r, c):
        if 0 <= r < grid_size and 0 <= c < grid_size:
            return heatmap[r, c]
        return heatmap[peak_row, peak_col]

    # 2. Get neighboring values along horizontal (x) direction
    left  = safe_val(peak_row, peak_col - 1)
    center = heatmap[peak_row, peak_col]
    right = safe_val(peak_row, peak_col + 1)
    dx = subpixel_peak_offset(left, center, right)  # subpixel offset along x

    # 3. Get neighboring values along vertical (y) direction
    top    = safe_val(peak_row - 1, peak_col)
    bottom = safe_val(peak_row + 1, peak_col)
    dy = subpixel_peak_offset(top, center, bottom)  # subpixel offset along y

    # 4. Refined subpixel location in the heatmap grid
    refined_col = peak_col + dx  # fractional x position
    refined_row = peak_row + dy  # fractional y position

    # 5. Invert normalization: pixel -> normalized space
    valid_min = padding * (grid_size - 1)
    valid_max = (1 - padding) * (grid_size - 1)
    x_norm = (refined_col - valid_min) / (valid_max - valid_min)
    z_norm = (refined_row - valid_min) / (valid_max - valid_min)

    # Clamp to avoid tiny numerical drift beyond [0, 1]
    x_norm = np.clip(x_norm, 0.0, 1.0)
    z_norm = np.clip(z_norm, 0.0, 1.0)

    # 6. Map normalized back to real-world coordinates
    coord_a_range = coord_max[0] - coord_min[0]
    coord_b_range = coord_max[1] - coord_min[1]
    coord_a = x_norm * coord_a_range + coord_min[0]
    coord_b = z_norm * coord_b_range + coord_min[1]

    return coord_a, coord_b

import torch

def subpixel_peak_offset_torch(v_prev: torch.Tensor, v_center: torch.Tensor, v_next: torch.Tensor) -> torch.Tensor:
    """
    Estimate the subpixel offset of a Gaussian-like peak using logarithmic interpolation of three adjacent samples.

    This method is commonly used for subpixel refinement in localization tasks, 
    e.g., finding the true peak of a discrete Gaussian or soft-argmax.

    Parameters
    ----------
    v_prev : torch.Tensor
        Value(s) of the neighbor pixel(s) before the peak (e.g. left or top).
    v_center : torch.Tensor
        Value(s) at the peak pixel.
    v_next : torch.Tensor
        Value(s) of the neighbor pixel(s) after the peak (e.g. right or bottom).

    Returns
    -------
    torch.Tensor
        Subpixel offset (delta) relative to the center pixel:
        - delta > 0 → true peak is shifted towards the 'next' pixel.
        - delta < 0 → true peak is shifted towards the 'previous' pixel.
        - delta = 0 → peak is exactly at the center pixel.

    Notes
    -----
    - The offset is computed using the log-ratio of neighbors:
      
      delta = 0.5 * (log(v_prev) - log(v_next)) /
                      (log(v_prev) - 2*log(v_center) + log(v_next))
    
    - A small epsilon is added to avoid log(0).
    - Works best for smooth, Gaussian-like distributions.
    """
    eps = 1e-12  # prevent log(0)
    v_prev = torch.clamp(v_prev, min=eps)
    v_center = torch.clamp(v_center, min=eps)
    v_next = torch.clamp(v_next, min=eps)

    numerator = torch.log(v_prev) - torch.log(v_next)
    denominator = torch.log(v_prev) - 2 * torch.log(v_center) + torch.log(v_next) + eps

    return 0.5 * numerator / denominator


def get_coordinates_from_heatmap_torch(
    heatmap: torch.Tensor,
    grid_size: int = 32,
    padding: float = 0.1,
    coord_min=(1000.0, 1000.0),
    coord_max=(6500.0, 6500.0)
) -> torch.Tensor:
    """
    Invert a 2D Gaussian heatmap to recover the original real-world coordinates with subpixel refinement.

    This function is the inverse of `create_gaussian_heatmap()`.
    It detects the maximum peak in the heatmap, refines its position using
    subpixel interpolation, and maps it back to the original coordinate system.

    Parameters
    ----------
    heatmap : torch.Tensor
        2D tensor of shape (grid_size, grid_size) representing the Gaussian heatmap.
        Can be on CPU or GPU.
    grid_size : int, optional
        Size of the heatmap grid (must match the one used during generation).
    padding : float, optional
        Padding fraction (0 to 0.5) used in the forward mapping. Ensures
        that the peak was kept away from the edges.
    coord_min : tuple of float, optional
        (min_a, min_b) defining the minimum range of the original real-world coordinates.
    coord_max : tuple of float, optional
        (max_a, max_b) defining the maximum range of the original real-world coordinates.

    Returns
    -------
    torch.Tensor
        A tensor of shape (2,) containing the recovered real-world coordinates:
        (coord_a, coord_b)

    Notes
    -----
    - The function performs **subpixel refinement** by analyzing the 
      log-ratio of the peak's neighboring pixels.
    - This allows exact recovery of the original real-world coordinates
      even when the Gaussian peak was located between grid cells.
    - If the peak is exactly on a grid cell (integer pixel), the offset is zero.
    - Padding, normalization, and coordinate scaling must match the forward mapping.

    Example
    -------
    >>> # Forward: create a heatmap from real coordinates (NumPy -> Torch)
    >>> heatmap = torch.tensor(create_gaussian_heatmap(3200, 4500, grid_size=128, sigma=2.0, padding=0.2))
    >>>
    >>> # Inverse: recover the original coordinates
    >>> coords_rec = invert_gaussian_heatmap_subpixel_torch(heatmap, grid_size=128, padding=0.2)
    >>> print(coords_rec)
    tensor([3200.0, 4500.0])  # matches original
    """

    # 1. Find the peak index
    peak_idx = torch.argmax(heatmap)
    peak_row = peak_idx // grid_size
    peak_col = peak_idx % grid_size

    # Helper to safely get neighbor values
    def safe_val(r, c):
        if (r >= 0) and (r < grid_size) and (c >= 0) and (c < grid_size):
            return heatmap[r, c]
        return heatmap[peak_row, peak_col]

    # 2. Horizontal neighbors
    left   = safe_val(peak_row, peak_col - 1)
    center = heatmap[peak_row, peak_col]
    right  = safe_val(peak_row, peak_col + 1)
    dx = subpixel_peak_offset_torch(left, center, right)

    # 3. Vertical neighbors
    top    = safe_val(peak_row - 1, peak_col)
    bottom = safe_val(peak_row + 1, peak_col)
    dy = subpixel_peak_offset_torch(top, center, bottom)

    # 4. Refined subpixel location
    refined_col = peak_col.to(torch.float32) + dx
    refined_row = peak_row.to(torch.float32) + dy

    # 5. Normalize back to [0, 1] range
    valid_min = padding * (grid_size - 1)
    valid_max = (1 - padding) * (grid_size - 1)
    x_norm = (refined_col - valid_min) / (valid_max - valid_min)
    z_norm = (refined_row - valid_min) / (valid_max - valid_min)

    # Clamp small numerical drift
    x_norm = torch.clamp(x_norm, 0.0, 1.0)
    z_norm = torch.clamp(z_norm, 0.0, 1.0)

    # 6. Map normalized → real-world coords
    coord_a_range = coord_max[0] - coord_min[0]
    coord_b_range = coord_max[1] - coord_min[1]

    coord_a = x_norm * coord_a_range + coord_min[0]
    coord_b = z_norm * coord_b_range + coord_min[1]

    return torch.stack([coord_a, coord_b])


def plot_generated_heatmaps_2C_with_coords(
    ground_truth, condition, predictions, ncols, nrows, 
    ground_truth_coords=None, predicted_coords=None, figsize=(10, 12), dpi=300, clip=95,
    cmap='jet',fontsize=12, savefig=False, save_path='./', save_name='generated_vs_groundtruth_with_coords.jpg'):
    """
    Function to display heatmaps with coordinates as titles and the colorbar only for the last column.
    """
    # Convert tensors to numpy if needed
    preds = predictions.detach().cpu().numpy() if isinstance(predictions, torch.Tensor) else predictions
    heatmaps = ground_truth.detach().cpu().numpy() if isinstance(ground_truth, torch.Tensor) else ground_truth
    waveforms = condition.detach().cpu().numpy() if isinstance(condition, torch.Tensor) else condition
    
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, dpi=dpi)
    fig.subplots_adjust(hspace=0.2, wspace=0.05)
    
    sampling_rate = 200.0
    t1 = np.arange(0, 620)/sampling_rate
    
    cbar_mappable = None
    
    for i in range(nrows):
        # Symmetric clip for visualization
        waveform = waveforms[i]
        vm = np.percentile(np.abs(waveform), clip)
        axes[i, 0].imshow(waveform.T, cmap='gray', aspect='auto', vmin=-vm, vmax=vm, extent=[0, waveform.shape[0], t1[-1], t1[0]])
        axes[i, 0].set_ylabel('time (s)', fontsize=fontsize, labelpad=1)
        axes[i, 0].tick_params(labelsize=fontsize-1, width=0.2,length=1, pad=1)
        axes[i, 0].set_xticks([])
        # Add vertical yellow lines at component boundaries
        for x in [69, 138]:
            axes[i, 0].axvline(x - 0.5, color='yellow', linewidth=0.2)
        for spine in axes[i, 0].spines.values():
            spine.set_visible(False)
        # Add component labels manually
        x_locs = [34.5, 103.5, 172.5]
        labels = [r'X$_\mathrm{c}$', r'Y$_\mathrm{c}$', r'Z$_\mathrm{c}$']
        for xpos, label in zip(x_locs, labels):
            axes[i, 0].text(xpos, (waveforms[i].shape[1] + 5)/sampling_rate, label, fontsize=(fontsize),
                    ha='center', va='top', color='black')

        
        axes[i, 1].imshow(heatmaps[i, 0], cmap=cmap, aspect='auto')
        axes[i, 1].set_xticks([])
        axes[i, 1].set_yticks([])
        for spine in axes[i, 1].spines.values():
            spine.set_visible(False)
        
        axes[i, 2].imshow(preds[i, 0], cmap=cmap, aspect='auto')
        axes[i, 2].set_xticks([])
        axes[i, 2].set_yticks([])
        for spine in axes[i, 2].spines.values():
            spine.set_visible(False)
        
        axes[i, 3].imshow(heatmaps[i, 1], cmap=cmap, aspect='auto')
        axes[i, 3].set_xticks([])
        axes[i, 3].set_yticks([])
        for spine in axes[i, 3].spines.values():
            spine.set_visible(False)
        
        im = axes[i, 4].imshow(preds[i, 1], cmap=cmap, aspect='auto')
        axes[i, 4].set_ylabel('Z (m)', fontsize=fontsize, labelpad=1)
        axes[i, 4].yaxis.set_label_position('right')
        axes[i, 4].set_xticks([])
        axes[i, 4].set_yticks([])
        for spine in axes[i, 4].spines.values():
            spine.set_visible(False)
        cbar_mappable = im
        
        # Set titles for coordinates
        if ground_truth_coords is not None and predicted_coords is not None:
            if i == 0:  # Only set titles for the first row to avoid clutter
                axes[i, 1].set_title(r'$\mathbf{GT:(X,\; Z)\,m}$' + '\n' + 
                                     f'({int(ground_truth_coords[i, 0])}, {int(ground_truth_coords[i, 1])})', fontsize=fontsize, pad=2)
                axes[i, 2].set_title(r'$\mathbf{Predicted:(X,\; Z)\,m}$' + '\n' + 
                                     f'({int(predicted_coords[i, 0])}, {int(predicted_coords[i, 1])})', fontsize=fontsize, pad=2)
                axes[i, 3].set_title(r'$\mathbf{GT:(Y,\; Z)\,m}$' + '\n' + 
                                     f'({int(ground_truth_coords[i, 2])}, {int(ground_truth_coords[i, 3])})', fontsize=fontsize, pad=2)
                axes[i, 4].set_title(r'$\mathbf{Predicted:(Y,\; Z)\,m}$' + '\n' + 
                                     f'({int(predicted_coords[i, 2])}, {int(predicted_coords[i, 3])})', fontsize=fontsize, pad=2)
            else:
                axes[i, 1].set_title(f'({int(ground_truth_coords[i, 0])}, {int(ground_truth_coords[i, 1])})', fontsize=fontsize, pad=2)
                axes[i, 2].set_title(f'({int(predicted_coords[i, 0])}, {int(predicted_coords[i, 1])})', fontsize=fontsize, pad=2)
                axes[i, 3].set_title(f'({int(ground_truth_coords[i, 2])}, {int(ground_truth_coords[i, 3])})', fontsize=fontsize, pad=2)
                axes[i, 4].set_title(f'({int(predicted_coords[i, 2])}, {int(predicted_coords[i, 3])})', fontsize=fontsize, pad=2)
            
        # Add a single colorbar on the extreme right for the last heatmap column
        vmin, vmax = 0.0, 1.0 # cbar_mappable.get_clim()
        ax4 = axes[i, -1]  # Get the last column of the first row for colorbar placement
        if cbar_mappable is not None:
            cax = fig.add_axes([ax4.get_position().x1 + 0.02, ax4.get_position().y0, ax4.get_position().width*0.06, ax4.get_position().height])  # [left, bottom, width, height]
            cbar = fig.colorbar(cbar_mappable, cax=cax)
            cbar.ax.tick_params(labelsize=fontsize, length=0, pad=1)
            cbar.set_ticks([0.0, 1.0])
            cbar.set_ticklabels([f'{vmin:.1f}', f'{vmax:.1f}'])
            # cbar.set_label('Normalised Probability Density', fontsize=fontsize-1, labelpad=1)
            cbar.ax.yaxis.set_ticks_position('right')
            for spine in cbar.ax.spines.values():
                spine.set_visible(False)
    axes[0, 0].set_title('Condition', fontsize=fontsize, fontweight='bold', pad=3)
    axes[-1, 1].set_xlabel('X (m)', fontsize=fontsize, labelpad=1)
    axes[-1, 2].set_xlabel('X (m)', fontsize=fontsize, labelpad=1)
    axes[-1, 3].set_xlabel('Y (m)', fontsize=fontsize, labelpad=1)
    axes[-1, 4].set_xlabel('Y (m)', fontsize=fontsize, labelpad=1)
            
    # plt.tight_layout()
    if savefig:
        plt.savefig(os.path.join(save_path, save_name), bbox_inches='tight', dpi=dpi)        
    plt.show()
    
def compute_error_metrics(ground_truth_coords, predicted_coords):
    """
    Compute Mean Squared Error (MSE), Mean Absolute Error (MAE), Standard Deviation (STD), and Coefficient of Determination (R²)
    for each coordinate axis.

    Parameters:
        ground_truth_coords (np.ndarray): Ground-truth coordinates of shape (N, 6).
        predicted_coords (np.ndarray): Predicted coordinates of shape (N, 6).

    Returns:
        dict: Dictionary containing MSE, MAE, STD, and R² for each axis.
    """
    # Compute element-wise error
    errors = ground_truth_coords - predicted_coords
    # print(errors[0])
    
    # Compute MSE using sklearn's mean_squared_error
    mse_per_axis = [mean_squared_error(ground_truth_coords[:, i], predicted_coords[:, i]) for i in range(ground_truth_coords.shape[1])]
    
    # Compute MAE
    mae_per_axis = np.mean(np.abs(errors), axis=0)
    
    # Compute standard deviation of errors
    std_per_axis = np.std(errors, axis=0)
    
    # Compute R² score for each axis
    r2_per_axis = [r2_score(ground_truth_coords[:, i], predicted_coords[:, i]) for i in range(ground_truth_coords.shape[1])]
    
    # Define axis labels
    axis_labels = ['X', 'Y', 'Z']
    
    # Store results in a dictionary
    metrics = {
        axis_labels[i]: {'MSE': mse_per_axis[i], 'MAE': mae_per_axis[i], 'STD': std_per_axis[i], 'R²': r2_per_axis[i]}
        for i in range(ground_truth_coords.shape[1])
    }
    
    # Print results
    for axis, values in metrics.items():
        print(f"Axis {axis}: MSE = {values['MSE']:.4f}, MAE = {values['MAE']:.4f}, STD = {values['STD']:.4f}, R² = {values['R²']:.4f}")
    
    return metrics

def compute_error_metrics_torch(ground_truth_coords: torch.Tensor, predicted_coords: torch.Tensor):
    """
    Compute MSE, MAE, STD, and R² for each coordinate axis using PyTorch.

    Parameters:
        ground_truth_coords (torch.Tensor): Ground-truth tensor of shape (N, D).
        predicted_coords (torch.Tensor): Predicted tensor of shape (N, D).

    Returns:
        dict: Dictionary containing MSE, MAE, STD, and R² for each axis.
    """
    assert ground_truth_coords.shape == predicted_coords.shape, "Shape mismatch between ground truth and predictions"

    # Compute element-wise error
    errors = ground_truth_coords - predicted_coords
    # print(errors.max())

    # Compute metrics
    mse_per_axis = torch.mean(errors ** 2, dim=0)
    mae_per_axis = torch.mean(torch.abs(errors), dim=0)
    std_per_axis = torch.std(errors, dim=0)

    # Compute R² per axis
    ss_res = torch.sum(errors ** 2, dim=0)
    ss_tot = torch.sum((ground_truth_coords - torch.mean(ground_truth_coords, dim=0)) ** 2, dim=0)
    r2_per_axis = 1 - ss_res / ss_tot

    # Define axis labels
    axis_labels = ['X', 'Y', 'Z']
    D = ground_truth_coords.shape[1]
    axis_labels = axis_labels[:D]  # adapt to actual dimensionality

    # Build metrics dictionary
    metrics = {
        axis_labels[i]: {
            'MSE': mse_per_axis[i].item(),
            'MAE': mae_per_axis[i].item(),
            'STD': std_per_axis[i].item(),
            'R²': r2_per_axis[i].item()
        } for i in range(D)
    }

    # Print metrics
    for axis, vals in metrics.items():
        print(f"Axis {axis}: MSE = {vals['MSE']:.4f}, MAE = {vals['MAE']:.4f}, STD = {vals['STD']:.4f}, R² = {vals['R²']:.4f}")

    return metrics

# Automatically determine the experiment version
def get_next_version_dir(base_dir):
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    existing_versions = [d for d in os.listdir(base_dir) if d.startswith("v")]
    if not existing_versions:
        return os.path.join(base_dir, "v1")
    else:
        existing_versions = sorted([int(d[1:]) for d in existing_versions])
        next_version = existing_versions[-1] + 1
        return os.path.join(base_dir, f"v{next_version}")


def get_current_version_dir(base_dir, task_dir):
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
    return os.path.join(base_dir, f"v{current_version}/{task_dir}")

def load_ddp_model_without_ddp(model, model_path, device='cpu'):
    state_dict = torch.load(model_path, map_location=device, weights_only=True)  # Load the state dict from the file

    # Handle DDP wrapping
    if "module." in list(state_dict.keys())[0]:
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_key = k.replace("module.", "")
            new_state_dict[new_key] = v
        state_dict = new_state_dict

    model.load_state_dict(state_dict, strict=False)  # Load weights into model
    return model  # Return the updated model


def load_model_auto(model, model_path, device='cpu', strict=True):
    """
    Load a model state dict, automatically handling DDP (module.) prefixes if needed.

    Args:
        model (torch.nn.Module): The model to load weights into.
        model_path (str): Path to the model weights (.pt file).
        device (str or torch.device): Device to map the weights to.
        strict (bool): Whether to strictly enforce that the keys match.

    Returns:
        torch.nn.Module: The model with loaded weights.
    """
    import torch
    from collections import OrderedDict

    state_dict = torch.load(model_path, map_location=device, weights_only=True)

    # If saved with DDP, keys will start with 'module.'
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        # Handle cases like checkpoint files with extra dict nesting
        state_dict = state_dict['state_dict']

    first_key = next(iter(state_dict))
    if first_key.startswith("module."):
        # Strip 'module.' from keys
        new_state_dict = OrderedDict((k.replace("module.", ""), v) for k, v in state_dict.items())
        state_dict = new_state_dict

    model.load_state_dict(state_dict, strict=strict)
    return model

def plot_3C_shot_gather_imshow(data_list, clip_percentage=99.9, cmap='seismic', extent=None, figsize=(6, 3), dpi=300, sub_titles=['X Component', 'Y Component', 'Z Component'], sup_title=''):
    """
    Plots three-component (3C) shot gathers side by side.

    Args:
        data_list (list of np.array): List containing three 2D numpy arrays representing the three components.
        clip_percentage (int): Clipping percentage for visualization.
        cmap (str): Colormap to use.
        extent (tuple): Extent of the x and y axes.
        figsize (tuple): Figure size.
        dpi (int): Resolution of the plot.
        titles (list of str): Titles for each subplot.
        plot_ref (bool): Whether to plot a reference trace.
        ref_trace (int): Index of reference trace.
        factor (float): Scaling factor for reference trace.
        time (np.array): Time array for reference trace.

    Returns:
        None
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi, sharey=True)  # Create 3 subplots side by side

    for i, ax in enumerate(axes):
        data = data_list[i]  # Extract the i-th component
        vm = np.percentile(data, clip_percentage)  # Compute clipping limit

        ax.imshow(data.T, aspect='auto', cmap=cmap, extent=extent, vmin=-vm, vmax=vm)

        ax.set_xlabel('Traces')
        if i == 0:
            ax.set_ylabel('Time (s)')  # Only set ylabel for the first subplot
        ax.set_title(sub_titles[i], fontweight='normal', fontsize=9)

    fig.suptitle(sup_title, y=0.92, fontweight='bold')
    fig.tight_layout()
    fig.show()
    
def plot_generated_field_heatmaps_2C(condition, predictions, ncols, nrows,
                                     predicted_coords=None, events_dict=None,
                                     figsize=(10, 12), dpi=300, cmap='jet',
                                     clip=99.8, fontsize=12, savefig=False,
                                     save_path='./', save_name='generated_field_heatmaps_with_coords.png'):
    """
    Display waveform and heatmap predictions with formatted vertical component separators.
    Works for both nrows=1 and nrows>1. Assumes ncols>=3 (waveform, heatmap1, heatmap2).
    """
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    # Convert tensors to numpy
    preds = predictions.detach().cpu().numpy() if isinstance(predictions, torch.Tensor) else predictions
    waveforms = condition.detach().cpu().numpy() if isinstance(condition, torch.Tensor) else condition

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, dpi=dpi)

    # Normalize axes to a 2D array so axes[i, j] always works (handles nrows=1 / ncols=1 / 1x1)
    axes = np.atleast_2d(axes)
    
    # Reserve right space for the colorbar (prevents shrinking last column)
    fig.subplots_adjust(right=0.88, wspace=0.05, hspace=0.05)
    
    cbar_mappable = None
    # Define extent for heatmaps if needed
    xmin, xmax = 1000.85310369998, 5496.97810369998
    ymin, ymax = 1038.91030814033, 6500.41030814033
    zmin, zmax = 2013.49902, 4499.89697
    xextent = [round(xmin), round(xmax), round(zmax), round(zmin)]  # note: zmax first to have depth increasing downward
    yextent = [round(ymin), round(ymax), round(zmax), round(zmin)]
    
    sampling_rate = 200.0
    t1 = np.arange(0, 620)/sampling_rate

    for i in range(nrows):
        # --- Column 0: waveform ---
        ax0 = axes[i, 0]
        waveform = waveforms[i]  # expected shape: (n_receivers, n_samples)

        # Symmetric clip for visualization
        vm = np.percentile(np.abs(waveform), clip)
        ax0.imshow(waveform.T, cmap='gray', aspect='auto', vmin=-vm, vmax=vm, extent=[0, waveform.shape[0], t1[-1], t1[0]])
        ax0.set_ylabel('time (s)', fontsize=fontsize, labelpad=1)
        ax0.tick_params(labelsize=fontsize-1, length=1, pad=1)
        ax0.set_xticks([])

        # Add vertical yellow lines at component boundaries (adjust indices as needed)
        for x in [69, 138]:
            ax0.axvline(x - 0.5, color='yellow', linewidth=0.2)

        # Hide axes and add component labels as text (X, Y, Z) above/below plot
        x_locs = [34.5, 103.5, 172.5]
        labels = [r'X$_\mathrm{comp}$', r'Y$_\mathrm{comp}$', r'Z$_\mathrm{comp}$']
        # Place labels just below the image
        y_text = waveform.shape[1] + 5
        for xpos, label in zip(x_locs, labels):
            ax0.text(xpos, y_text/sampling_rate, label, fontsize=(fontsize),
                     ha='center', va='top', color='black')

        # Title with magnitude if available
        if events_dict and f"Event_{i+1}" in events_dict and "Magnitude" in events_dict[f"Event_{i+1}"]:
            mw = events_dict[f"Event_{i+1}"]["Magnitude"]
            ax0.set_title(f'M$_w$ = {mw:.2f}', fontsize=fontsize, pad=2)
        else:
            ax0.set_title(f'Event {i+1}', fontsize=fontsize, pad=2)

        # --- Column 1: predicted heatmap 1 ---
        ax1 = axes[i, 1]
        ax1.imshow(preds[i, 0], cmap=cmap, aspect='auto', extent=xextent)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_xlabel('X (m)', fontsize=fontsize, labelpad=1)

        if predicted_coords is not None:
            ax1.set_title(f'(X, Z)=({int(predicted_coords[i, 0])}, {int(predicted_coords[i, 1])}) m',
                          fontsize=fontsize, pad=2)

        # --- Column 2: predicted heatmap 2 ---
        ax2 = axes[i, 2]
        im = ax2.imshow(preds[i, 1], cmap=cmap, aspect='auto', extent=yextent)
        if cbar_mappable is None:
            cbar_mappable = im  # For colorbar
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.yaxis.set_ticks_position('right')
        ax2.yaxis.set_label_position('right')
        ax2.set_xlabel('Y (m)', fontsize=fontsize, labelpad=1)
        ax2.set_ylabel('Z (m)', fontsize=fontsize, labelpad=1)
        
        if predicted_coords is not None:
            ax2.set_title(f'(Y, Z)=({int(predicted_coords[i, 2])}, {int(predicted_coords[i, 3])}) m',
                          fontsize=fontsize, pad=2)
    
    for ax in [ax0, ax1, ax2]:
        for spine in ax.spines.values():
            spine.set_visible(False)
          
    # Add a single colorbar on the extreme right for the last heatmap column
    vmin, vmax = 0.0, 1.0 # cbar_mappable.get_clim()
    if cbar_mappable is not None:
        cax = fig.add_axes([ax2.get_position().x1 + 0.06, ax2.get_position().y0, ax2.get_position().width*0.06, ax2.get_position().height])  # [left, bottom, width, height]
        cbar = fig.colorbar(cbar_mappable, cax=cax)
        cbar.ax.tick_params(labelsize=fontsize, length=1, pad=1)
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels([f'{vmin:.1f}', f'{vmax:.1f}'])
        cbar.set_label('Normalised Probability Density', fontsize=fontsize-1, labelpad=1)
        cbar.ax.yaxis.set_ticks_position('left')
        for spine in cbar.ax.spines.values():
            spine.set_visible(False)

    # fig.tight_layout(rect=[0, 0, 0.88, 1])
    if savefig:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, save_name), bbox_inches='tight', dpi=dpi)
    plt.show()

def compute_field_predicted_coordinates(sample, grid_size=32, padding=0.1):
    # Define the coordinate ranges
    # xmin, xmax, ymin, ymax, zmin, zmax are the real-world coordinates
    # Adjust these values based on your specific dataset
    xmin, xmax = 1000.85310369998, 5496.97810369998
    ymin, ymax = 1038.91030814033, 6500.41030814033
    zmin, zmax = 2013.49902, 4499.89697

    # Seperate the generated sample and heatmap into xz and yz components
    # Assuming sample and heatmap are in the format (B, 2, H, W)
    # where B is the batch size, 2 is for xz and yz components, and
    # H and W are the height and width of the heatmaps.

    ## generated_norm, test_locations = sample, heatmap
    generated_field_xz, generated_field_yz = sample[:, 0, :, :], sample[:, 1, :, :]

    # Compute X-Z coordinates from the heatmaps
    # The heatmaps are assumed to be normalized and in the range [-1, 1]
    xz_min_coords, xz_max_coords = [xmin, zmin], [xmax, zmax]
    xz_coords_pred = torch.stack([get_coordinates_from_heatmap_torch(generated_field_xz[i], grid_size=grid_size, padding=padding, coord_min=xz_min_coords, coord_max=xz_max_coords) for i in range(generated_field_xz.shape[0])])

    # Compute Y-Z coordinates from the heatmaps
    # The heatmaps are assumed to be normalized and in the range [-1, 1]
    yz_min_coords, yz_max_coords = [ymin, zmin], [ymax, zmax]
    yz_coords_pred = torch.stack([get_coordinates_from_heatmap_torch(generated_field_yz[i], grid_size=grid_size, padding=padding, coord_min=yz_min_coords, coord_max=yz_max_coords) for i in range(generated_field_yz.shape[0])])

    # Combine the X-Z and Y-Z coordinates into a single array
    predicted_coords    = torch.cat((xz_coords_pred, yz_coords_pred), dim=1)

    print(f'Predicted coordinates shape: {predicted_coords.shape}')
    
    return predicted_coords


def plot_sensitivity_analysis_results_error(raw_waveform, norm_samples, test_heatmaps, 
                                            ground_truth_coords, prediction_errors, 
                                            noise_levels, test_sample=1, projection='XZ', font_size=10,
                                            savefig=False, save_path='./', 
                                            save_name='sensitivity_analysis_error_sample',
                                            dpi=300, figsize=(13.5, 3.4), clip=95):
    """
    Plot sensitivity analysis results for a given test sample.
    
    Parameters:
        raw_waveform (np.ndarray): Raw waveforms from sensitivity analysis.
        sa_norm_xz (np.ndarray): Normalized XZ heatmaps.
        sa_norm_yz (np.ndarray): Normalized YZ heatmaps.
        test_locations_xz (np.ndarray): Test locations in XZ.
        ground_truth_coords (np.ndarray): Ground truth coordinates.
        sa_coords_pred (np.ndarray): Predicted coordinates from sensitivity analysis.
        noise_levels (list): List of noise levels used in the analysis.
        test_sample (int): Index of the test sample to visualize.
        projection (str): Projection type ('XZ' or 'YZ').
    """
    from matplotlib.gridspec import GridSpec
    import matplotlib.pyplot as plt
    import numpy as np
    import os   
    # fig, ax = plt.subplots(3, 8, figsize=(15, 5.5), dpi=300)
    
    if projection == 'XZ':
        sa_norm = norm_samples[:, test_sample, 0, :, :]
        test_locations = test_heatmaps[test_sample, 0, :, :]
        ground_truth_coords = ground_truth_coords[test_sample, 0:2]
        predictions =prediction_errors[:, 0, test_sample]
    elif projection == 'YZ':
        sa_norm = norm_samples[:, test_sample, 1, :, :]
        test_locations = test_heatmaps[test_sample, 1, :, :]
        ground_truth_coords = ground_truth_coords[test_sample, 2:4]
        predictions =prediction_errors[:, 1, test_sample]
    else:
        raise ValueError("Projection must be either 'XZ' or 'YZ'.")
    # Create figure with GridSpec: a big left panel and 7 columns on the right, 2 rows (gather + heatmap)
    ncols = len(sa_norm)
    fig = plt.figure(figsize=figsize, dpi=200) # (13, 3.4)
    gs = GridSpec(nrows=2, ncols=ncols+1, width_ratios=[1.25] + [1]*ncols, height_ratios=[1, 1], wspace=0.1, hspace=0.2)
    
    cbar_mappable = None
    # Left big clean heatmap
    ax_left = fig.add_subplot(gs[:, 0])
    ax_left.imshow(test_locations, cmap="jet", origin="upper", vmin=0, vmax=1)
    ax_left.set_xticks([]); ax_left.set_yticks([])
    for spine in ax_left.spines.values():
            spine.set_visible(False)
    # ax_left.axis('off')
    if projection == 'XZ':
        ax_left.set_xlabel(f'X (m)', fontsize=font_size, labelpad=1)
    else:
        ax_left.set_xlabel(f'Y (m)', fontsize=font_size, labelpad=1)
    ax_left.set_ylabel(f'Z (m)', fontsize=font_size, labelpad=1)
    ax_left.set_title(f'Ground-truth', fontsize=font_size)
 

    # Right columns
    sampling_rate = 200.0
    t1 = np.arange(0, 620)/sampling_rate
    color_map = ["#a2f24c","#9ff24c","#bdf24c", "#f2ec4c", "#f2f24c", "#f2bb4c", "#f2944c"]
    for i in range(len(noise_levels)):
        # Noisy gather (top row)
        
        vm = np.percentile(raw_waveform[i, test_sample, ...], clip)
        ax_g = fig.add_subplot(gs[0, i+1])
        ax_g.imshow(raw_waveform[i, test_sample, ...].squeeze().T, aspect='auto', cmap='gray', origin='upper', vmin=-vm, vmax=vm, extent=[0, 207, t1[-1], t1[0]])
        ax_g.set_xticks([])
        for spine in ax_g.spines.values():
            spine.set_visible(False)
        # Add vertical yellow lines at component boundaries
        for x in [69, 138]:
            ax_g.axvline(x - 0.5, color='yellow', linewidth=0.2)
        ax_g.set_title(f'{int(noise_levels[i]*100)}%', fontsize=font_size, pad=2)
        
        # Predicted heatmap (bottom row).
        ax_h = fig.add_subplot(gs[1, i+1])
        im = ax_h.imshow(sa_norm[i], aspect='auto', cmap='jet', origin='upper')
        ax_h.set_xticks([]); ax_h.set_yticks([])
        for spine in ax_h.spines.values():
            spine.set_visible(False)
        
        val = float(predictions[i])
        txt = ax_h.text(
            0.5, -0.08, f"{val:.2f} m",
            transform=ax_h.transAxes,   # position relative to the axes (0..1)
            ha="center", va="top", fontsize=font_size,
            bbox=dict(boxstyle="round,pad=0.25",
                    facecolor=color_map[i], #"#f2944c",  # light yellow
                    edgecolor="none")     # no border
        )
        # ---- ONLY annotate the second column (first noise level)
        if i == 0:
            # above the noisy-gather panel
            ax_g.text(-0.4, 1.03, f'Noise levels:',
                    transform=ax_g.transAxes, ha='center', va='bottom',
                    fontsize=font_size, fontweight='bold', clip_on=False)

            # below the heatmap panel
            ax_h.text(-0.7, -0.07, f'Prediction errors:',
                    transform=ax_h.transAxes, ha='center', va='top',
                    fontsize=font_size, fontweight='bold', clip_on=False)

        # --- ONLY set ylabel and colorbar for the last column
        if i == len(noise_levels) - 1:
            ax_g.imshow(raw_waveform[i, test_sample, ...].squeeze().T, aspect='auto', cmap='gray', origin='upper', vmin=-vm, vmax=vm, extent=[0, 207, t1[-1], t1[0]])
            ax_g.set_xticks([])
            ax_g.set_ylabel('time (s)', fontsize=font_size, labelpad=1)
            ax_g.tick_params(labelsize=font_size-2, length=1, width=1, pad=1)
            ax_g.yaxis.set_ticks_position('right')
            ax_g.yaxis.set_label_position('right')
            # Hide axes and add component labels as text (X, Y, Z) above/below plot
            x_locs = [34.5, 103.5, 172.5]
            labels = [r'X$_\mathrm{c}$', r'Y$_\mathrm{c}$', r'Z$_\mathrm{c}$']
            # Place labels just below the image
            y_text = 620 + 5
            for xpos, label in zip(x_locs, labels):
                ax_g.text(xpos, y_text/sampling_rate, label, fontsize=font_size-1,
                        ha='center', va='top', color='black')
                
             # Add a single colorbar on the extreme right for the last heatmap column
            vmin, vmax = 0.0, 1.0 # cbar_mappable.get_clim()
            
            # im = ax_h.imshow(sa_norm[i], aspect='auto', cmap='jet', origin='upper')
            cbar_mappable = im
            if cbar_mappable is not None:
                cax = fig.add_axes([ax_h.get_position().x1 + 0.01, ax_h.get_position().y0, ax_h.get_position().width*0.06, ax_h.get_position().height])  # [left, bottom, width, height]
                cbar = fig.colorbar(cbar_mappable, cax=cax)
                cbar.ax.tick_params(labelsize=font_size, length=0, pad=1)
                cbar.set_ticks([0.0, 1.0])
                cbar.set_ticklabels([f'{vmin:.1f}', f'{vmax:.1f}'])
                # cbar.set_label('Normalised Probability Density', fontsize=font_size-2, labelpad=1)
                cbar.ax.yaxis.set_ticks_position('right')
                for spine in cbar.ax.spines.values():
                    spine.set_visible(False)
        else:
            ax_g.set_yticks([]) 
    # fig.tight_layout()
    if savefig:
        fig.savefig(os.path.join(save_path, f'sensitivity_analysis/{save_name}_{test_sample}_{projection}_results.jpg'), bbox_inches='tight', dpi=dpi)
    fig.show()


def plot_uncertainty_quantification(uq_raw_waveform, real_plot_gt, selected_indices, projection='XZ', dpi=100, ncols=8, nrows=8, savefig=False, save_path='./'):
    """
    Plot uncertainty quantification results.
    
    Parameters:
        uq_raw_waveform (np.ndarray): Raw waveforms for uncertainty quantification.
        real_plot_gt_yz (np.ndarray): Ground truth YZ heatmaps.
        selected_indices (list): Indices of the realizations to plot.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    # nrows, ncols = 8, 8
    if projection == 'XZ':
        real_plot_gt = real_plot_gt[:, :, 0, :, :].squeeze()
    elif projection == 'YZ':
        real_plot_gt = real_plot_gt[:, :, 1, :, :].squeeze()
    else:
        raise ValueError("Projection must be either 'XZ' or 'YZ'.")

    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols*2, nrows*2), dpi=dpi)
    for i, col in enumerate(selected_indices):
        axs[0, i+2].set_title(f'N = {col+1}')
    axs[0, 0].set_title("Condition", fontweight='bold')
    axs[0, 1].set_title("G-Truth", fontweight='bold')
    axs[0, -2].set_title("Mean", fontweight='bold')
    axs[0, -1].set_title("STD", fontweight='bold')

    for row in range(nrows):
        vm = np.percentile(uq_raw_waveform[row], 99)
        axs[row, 0].imshow(uq_raw_waveform[row].T, aspect='auto', cmap='gray', vmin=-vm, vmax=vm)
        axs[row, 0].axis('off')
        for col in range(1, ncols):
            axs[row, col].imshow(real_plot_gt[row, col-1], aspect='auto', cmap='jet')
            axs[row, col].axis('off')
        
    fig.tight_layout()
    if savefig:
        plt.savefig(os.path.join(save_path, f'uncertainty_quantification/uncertainty_quantification_{projection}.jpg'), dpi=300, bbox_inches='tight')
    fig.show()

def plot_summary_uncertainty_quantification(uq_raw_waveform, real_plot_gt, projection='XZ', clip=95, nrows=8, fig_size=(8, 8), fontsize=8, 
                                            savefig=False, save_path='./', save_name='summary_uncertainty_quantification', dpi=300):
    """
    Plot uncertainty quantification results.
    
    Parameters:
        uq_raw_waveform (np.ndarray): Raw waveforms for uncertainty quantification.
        real_plot_gt_yz (np.ndarray): Ground truth YZ heatmaps.
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    # nrows, ncols = 8, 8
    if projection == 'XZ':
        real_plot_gt = real_plot_gt[:, :, 0, :, :].squeeze()
    elif projection == 'YZ':
        real_plot_gt = real_plot_gt[:, :, 1, :, :].squeeze()
    else:
        raise ValueError("Projection must be either 'XZ' or 'YZ'.")
    
    # Ensure NumPy array (important for min/max and imshow)
    if hasattr(real_plot_gt, "detach"):
        real_plot_gt = real_plot_gt.detach().cpu().numpy()

    # --- Ground-truth maps are column index 0 ---
    gt_maps = real_plot_gt[0]        # shape: (nrows, nz, nx)
    vmin_gt = np.min(gt_maps)
    vmax_gt = np.max(gt_maps)
    
    sampling_rate = 200.0
    t1 = np.arange(0, 620)/sampling_rate

    gt_mappable = None
    
    ncols = 4
    fig, axs = plt.subplots(nrows, ncols, figsize=fig_size, dpi=dpi)
    # Normalize axes to a 2D array so axes[i, j] always works (handles nrows=1 / ncols=1 / 1x1)
    axs = np.atleast_2d(axs)
    
    # Reserve right space for the colorbar (prevents shrinking last column)
    fig.subplots_adjust(wspace=0.05, hspace=0.07)

    
    axs[0, 0].set_title("Condition", fontweight='bold', fontsize=fontsize, pad=1)
    axs[0, 1].set_title("G-Truth", fontweight='bold', fontsize=fontsize, pad=1)
    axs[0, 2].set_title("Mean", fontweight='bold', fontsize=fontsize, pad=1)
    axs[0, 3].set_title("STD", fontweight='bold', fontsize=fontsize, pad=1)

    for row in range(nrows):
        vm = np.percentile(uq_raw_waveform[row], clip)
        axs[row, 0].imshow(uq_raw_waveform[row].T, aspect='auto', cmap='gray', vmin=-vm, vmax=vm, extent=[0, uq_raw_waveform[row].shape[0], t1[-1], t1[0]])
        axs[row, 0].set_ylabel('time (s)', fontsize=fontsize, labelpad=1)
        axs[row, 0].tick_params(labelsize=fontsize-1, width=0.2,length=1, pad=1)
        axs[row, 0].set_xticks([])
        for spine in axs[row, 0].spines.values():
                 spine.set_visible(False)
        # Add vertical yellow lines at component boundaries
        for x in [69, 138]:
            axs[row, 0].axvline(x - 0.5, color='yellow', linewidth=0.5)
        
        if row == nrows - 1:
        # Add component labels as text
            x_locs = [34.5, 103.5, 172.5]
            labels = [r'X$_\mathrm{c}$', r'Y$_\mathrm{c}$', r'Z$_\mathrm{c}$']
            for xpos, label in zip(x_locs, labels):
                axs[row, 0].text(xpos, (uq_raw_waveform[row].shape[1]+5)/sampling_rate, label, fontsize=fontsize,
                        ha='center', va='top', color='black')  # adjust y as needed
        for col in range(ncols - 1):  # col = 0,1,2 -> subplot col = 1,2,3
            ax = axs[row, col + 1]
            im = ax.imshow(real_plot_gt[col, row], aspect='auto', cmap='jet')

            is_last_heatmap_col = (col == (ncols - 2))   # col==2 -> subplot column 3 (STD)
            is_bottom_row = (row == (nrows - 1))
            if is_bottom_row:
                ax.set_xlabel('Y (m)' if projection == 'YZ' else 'X (m)',
                            fontsize=fontsize, labelpad=1)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.set_xticks([])
                ax.set_yticks([])

            # Store GT mappable for colorbar (use physical scale)
            if col == 0 and row == 0:
                gt_mappable = im


            # Ticks/labels: only keep them for the last column, and only label on bottom-right
            if is_last_heatmap_col:
                ax.set_ylabel('Z (m)', fontsize=fontsize, labelpad=1)
                ax.yaxis.set_label_position('right')

            for spine in ax.spines.values():
                spine.set_visible(False)
    # Add a single colorbar on the extreme right for the GT column
    # vmin, vmax = 0.0, 1.0
    if gt_mappable is not None:
        ax = axs[-1, -1]  # Get the last column of the last row for colorbar placement
        cax = fig.add_axes([ax.get_position().x1 + 0.04, ax.get_position().y0+0.2, ax.get_position().width*0.06, ax.get_position().height*2])  # [left, bottom, width, height]
        cbar = fig.colorbar(gt_mappable, cax=cax)
        cbar.ax.tick_params(labelsize=fontsize, length=0, pad=1)
        cbar.set_ticks([vmin_gt, vmax_gt])
        cbar.set_ticklabels([f'{vmin_gt:.1f}', f'{vmax_gt:.1f}'])
        # cbar.set_label('Normalised Probability Density', fontsize=fontsize-1, labelpad=1)
        cbar.ax.yaxis.set_ticks_position('right')
        for spine in cbar.ax.spines.values():
            spine.set_visible(False)

    # fig.tight_layout()
    if savefig:
        plt.savefig(os.path.join(save_path, f'uncertainty_quantification/{save_name}_{projection}.png'), 
                    dpi=dpi, bbox_inches='tight')
    fig.show()
