import numpy as np
import cv2
import torch.nn as nn
import torch
import h5py
import os
from tqdm import tqdm
from data.model2_preprocess import load_and_preprocess_test_storm

def predict_full_sequence(storm_images, model_predictions, alpha=0.8):
    """
    Predicts a full 36-frame storm sequence using optical flow and ML model augmentation.

    Parameters
    ----------
    storm_images : numpy.ndarray
        First two VIL frames predicted by the ML model (shape: H, W, 2).
    model_predictions : numpy.ndarray
        ML model-predicted frames from frame 3 to 36 (shape: H, W, 34).
    alpha : float, optional
        Weight for blending optical flow and ML model predictions (default is 0.5).

    Returns
    -------
    numpy.ndarray
        Full predicted sequence of shape (H, W, 36).
    """
    H, W = storm_images.shape[:2]
    predicted_sequence = np.zeros((H, W, 36))
    predicted_sequence[:, :, :2] = storm_images  # First two frames from model predictions

    # Apply optical flow to predict frames 3 to 36
    for t in range(2, 36):
        prev_frame = predicted_sequence[:, :, t - 2]  # Frame at t-2
        current_frame = predicted_sequence[:, :, t - 1]  # Frame at t-1

        # Compute optical flow between t-2 and t-1
        flow = cv2.calcOpticalFlowFarneback(prev_frame, current_frame, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        new_x = (x_coords + flow[..., 0]).clip(0, W - 1).astype(np.float32)
        new_y = (y_coords + flow[..., 1]).clip(0, H - 1).astype(np.float32)
        optical_pred = cv2.remap(current_frame, new_x, new_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Blend optical flow with ML prediction
        model_pred = model_predictions[:, :, t - 2]
        final_pred = alpha * optical_pred + (1 - alpha) * model_pred
        predicted_sequence[:, :, t] = final_pred

    return predicted_sequence

class UNet(nn.Module):
    """
    U-Net model for image-to-image prediction.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default is 3).
    out_channels : int, optional
        Number of output channels (default is 1).
    """

    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )

        def up_block(in_c, out_c):
            return nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2),
                nn.ReLU(inplace=True)
            )

        self.encoder1 = conv_block(in_channels, 64)
        self.encoder2 = conv_block(64, 128)
        self.encoder3 = conv_block(128, 256)
        self.encoder4 = conv_block(256, 512)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = conv_block(512, 1024)

        self.up4 = up_block(1024, 512)
        self.decoder4 = conv_block(1024, 512)
        self.up3 = up_block(512, 256)
        self.decoder3 = conv_block(512, 256)
        self.up2 = up_block(256, 128)
        self.decoder2 = conv_block(256, 128)
        self.up1 = up_block(128, 64)
        self.decoder1 = conv_block(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Forward pass of the U-Net model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, in_channels, height, width).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, out_channels, height, width).
        """
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.decoder4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.decoder3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.decoder2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.decoder1(torch.cat([d1, e1], dim=1))

        return self.final_conv(d1)
    
def predict_and_apply_optical_flow(model, h5_file, output_dir, alpha=0.5, device='cuda'):
    """
    Predicts VIL frames using the model and applies optical flow for temporal consistency.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model for predicting VIL frames.
    h5_file : str
        Path to the HDF5 file containing test data.
    output_dir : str
        Directory to save the predictions.
    alpha : float, optional
        Weight for blending optical flow and model predictions (default is 0.5).
    device : str, optional
        Device to run the prediction (default is 'cuda').
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()  # Set model to evaluation mode

    with h5py.File(h5_file, 'r') as f:
        storm_ids = list(f.keys())

    for storm_id in tqdm(storm_ids, desc="Processing storms"):
        # Load and preprocess input data
        inputs = load_and_preprocess_test_storm(storm_id, h5_file)
        inputs = torch.tensor(inputs, dtype=torch.float32).to(device)  # (36, 3, 384, 384)
        model_predictions = []

        # Predict VIL using the model for all 36 frames
        with torch.no_grad():
            for i in range(36):
                frame_input = inputs[i:i+1]  # Shape: (1, 3, 384, 384)
                frame_pred = model(frame_input).cpu().numpy()  # Shape: (1, 1, 384, 384)
                model_predictions.append(frame_pred[0, 0])

        model_predictions = np.stack(model_predictions, axis=-1)  # Shape: (384, 384, 36)

        # Apply optical flow for the full sequence
        vil_sequence = predict_full_sequence(model_predictions[:, :, :2], model_predictions[:, :, 2:], alpha)

        # Save the final predicted VIL sequence
        np.save(os.path.join(output_dir, f"{storm_id}_final_vil.npy"), vil_sequence)

    print(f"Final VIL predictions with optical flow saved to {output_dir}")