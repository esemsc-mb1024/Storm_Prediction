import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from IPython.display import clear_output
import torch
import torch.nn as nn
from data.model2_preprocess import gamma_correction, load_and_preprocess_test_storm
import os
import h5py
from tqdm import tqdm



def compute_metrics(predicted_sequence, ground_truth):
    """
    Computes error metrics (MSE, SSIM, PSNR) between predicted and actual storm images.

    Parameters
    ----------
    predicted_sequence : numpy.ndarray
        Full 36-frame predicted sequence (H, W, 36).
    ground_truth : numpy.ndarray
        Actual storm frames (H, W, 36).

    Returns
    -------
    dict
        Dictionary containing MSE, SSIM, and PSNR for each frame.
    """

    H, W, num_frames = predicted_sequence.shape
    mse_list, ssim_list, psnr_list = [], [], []

    for i in range(2, num_frames):  # Skip first two frames (they are original)
        pred = predicted_sequence[:, :, i]
        gt = ground_truth[:, :, i]  # Actual frame at same timestep

        mse = np.mean((pred - gt) ** 2)
        mse_list.append(mse)

        ssim_val = ssim(pred, gt, data_range=gt.max() - gt.min())
        ssim_list.append(ssim_val)

        psnr = 10 * np.log10(1.0 / mse) if mse > 0 else 100
        psnr_list.append(psnr)

    return {"MSE": mse_list, "SSIM": ssim_list, "PSNR": psnr_list}

def plot_losses(train_losses, val_losses):
    clear_output(wait=True)
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Training Loss", marker='o')
    plt.plot(val_losses, label="Validation Loss", marker='x')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

def conservation_loss(pred, target):
    """
    Computes the conservation loss of the whole image between predicted and target images.

    Parameters
    ----------
    pred : torch.Tensor
        Predicted image tensor.
    target : torch.Tensor
        Target image tensor.

    Returns
    -------
    torch.Tensor
        Scalar tensor representing conservation loss.
    """
    pred_sum = pred.sum(dim=(1, 2, 3))
    target_sum = target.sum(dim=(1, 2, 3))
    return torch.abs(pred_sum - target_sum).mean()

class L1ConservationLoss(nn.Module):
    """
    Loss function combining L1 loss with conservation loss.

    Parameters
    ----------
    cons_weight : float, optional
        Weight for the conservation loss term (default is 1e-2).
    """

    def __init__(self, cons_weight=1e-2):
        super(L1ConservationLoss, self).__init__()
        self.l1 = nn.L1Loss()
        self.cons_weight = cons_weight

    def forward(self, pred, target):
        """
        Computes the combined L1 and conservation loss.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted image tensor.
        target : torch.Tensor
            Target image tensor.

        Returns
        -------
        torch.Tensor
            Combined loss value.
        """
        l1_loss = self.l1(pred, target)
        cons_loss = conservation_loss(pred, target)
        return l1_loss + self.cons_weight * cons_loss
    
def plot_predictions_with_gamma(model, dataloader, device='cuda'):
    """
    Plots the predictions of a model along with the input channels, ground truth, and gamma-corrected predictions.

    Args:
        model (torch.nn.Module): The trained model to use for predictions.
        dataloader (torch.utils.data.DataLoader): DataLoader providing the input data and targets.
        device (str, optional): The device to run the model on. Default is 'cuda'.

    Returns:
        None: This function displays the plots and does not return any value.
    """
    model.eval()
    inputs, targets = next(iter(dataloader))  # Get a batch of samples
    inputs, targets = inputs.to(device), targets.to(device)

    with torch.no_grad():
        predictions = model(inputs).cpu()
        targets = targets.cpu()

    fig, axes = plt.subplots(len(inputs), 6, figsize=(18, 12))

    for i in range(len(inputs)):
        # Plot input channels
        axes[i, 0].imshow(inputs[i, 0].cpu(), cmap='jet')
        axes[i, 0].set_title("Input VIS")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(inputs[i, 1].cpu(), cmap='jet')
        axes[i, 1].set_title("Input IR069")
        axes[i, 1].axis('off')

        # Ground truth VIL
        axes[i, 2].imshow(targets[i, 0], cmap='jet')
        axes[i, 2].set_title("Ground Truth VIL")
        axes[i, 2].axis('off')

        # Predicted VIL
        axes[i, 3].imshow(predictions[i, 0], cmap='jet')
        axes[i, 3].set_title("Predicted VIL")
        axes[i, 3].axis('off')

        # Gamma-corrected prediction
        gamma_corrected = gamma_correction(predictions[i, 0], gamma=0.8)
        axes[i, 4].imshow(gamma_corrected, cmap='jet')
        axes[i, 4].set_title("Gamma Corrected VIL")
        axes[i, 4].axis('off')

    plt.tight_layout()
    plt.show()


def predict_all_storms_model(model, file_path, output_dir, device='cuda'):
    model.eval()
    os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn't exist

    with h5py.File(file_path, 'r') as f:
        storm_ids = list(f.keys())

    for storm_id in tqdm(storm_ids, desc="Predicting storms"):
        inputs = load_and_preprocess_test_storm(storm_id, file_path)
        inputs = torch.tensor(inputs, dtype=torch.float32).to(device)  # Shape: (36, 3, 384, 384)

        predictions = []
        with torch.no_grad():
            for i in range(36):  # Predict for each frame
                frame_input = inputs[i:i+1]  # Shape: (1, 3, 384, 384)
                frame_pred = model(frame_input).cpu().numpy()  # Shape: (1, 1, 384, 384)
                predictions.append(frame_pred[0, 0])

        # Stack predictions to shape (384, 384, 36)
        predictions = np.stack(predictions, axis=-1)  # (384, 384, 36)
        np.save(os.path.join(output_dir, f"{storm_id}_predictions.npy"), predictions)

    print(f"Predictions saved to {output_dir}")