from data.preprocess import min_max_normalize, copy_h5_file
from utils.data_loading import load_event

import numpy as np
import cv2
import torch
from torch.utils import data
import h5py



def upsample(img):
    """
    Upsamples an image to 384x384 resolution.

    Parameters
    ----------
    img : numpy.ndarray
        Input image.

    Returns
    -------
    numpy.ndarray
        Upsampled image.
    """
    return cv2.resize(img, (384, 384), interpolation=cv2.INTER_CUBIC)

def gamma_correction(image, gamma=1.0):
    """
    Apply gamma correction to an image.

    Parameters
    ----------
    image : numpy.ndarray
        Input image.
    gamma : float
        Gamma correction factor (default is 1.0).

    Returns
    -------
    numpy.ndarray
        Gamma-corrected image.
    """
    return np.power(image, gamma)

def preprocess_event(event, time_idx=None):
    """
    Preprocesses a weather event for model input.
    This function performs the following steps:
    1. Min-max normalization on VIS, IR069, and IR107 images.
    2. Upsamples IR069 and IR107 images to 384x384 resolution.
    3. Normalizes VIL values to the range [0, 1].
    4. Selects a random time index if not provided.
    5. Prepares input and target tensors for the model.
    Args:
        event (dict): A dictionary containing the event data with keys "vis", "ir069", "ir107", and "vil".
        time_idx (int, optional): The time index to select for the input and target tensors. If None, a random index is selected.
    Returns:
        tuple: A tuple containing:
            - input_tensor (np.ndarray): The input tensor of shape (3, 384, 384) with VIS, IR069, and IR107 channels.
            - target_tensor (np.ndarray): The target tensor of shape (1, 384, 384) with VIL values.
    """
    
    # Min-max normalization
    def min_max_normalize(img):
        return (img - img.min()) / (img.max() - img.min())

    # Upsample images to 384x384
    def upsample(img):
        return cv2.resize(img, (384, 384), interpolation=cv2.INTER_CUBIC)

    vis = min_max_normalize(event["vis"])  # Normalize VIS
    ir069 = upsample(min_max_normalize(event["ir069"]))  # Normalize and upsample IR069
    ir107 = upsample(min_max_normalize(event["ir107"]))  # Normalize and upsample IR107
    vil = event["vil"] / 255.0  # Normalize VIL to [0, 1]

    # If time index is not provided, select a random frame for training
    if time_idx is None:
        time_idx = np.random.randint(0, 36)

    # Prepare input and target tensors
    input_tensor = np.stack([vis[:, :, time_idx], ir069[:, :, time_idx], ir107[:, :, time_idx]], axis=0)  # (3, 384, 384)
    target_tensor = vil[np.newaxis, :, :, time_idx]  # (1, 384, 384)

    return input_tensor.astype(np.float32), target_tensor.astype(np.float32)

def fft_polar_transform(fft_magnitude):
    """
    Converts the FFT magnitude spectrum into polar coordinates.

    This transformation allows the analysis of frequency energy distribution
    based on angles, which is useful for detecting directional artifacts.

    Parameters
    ----------
    fft_magnitude : numpy.ndarray
        2D FFT magnitude spectrum.

    Returns
    -------
    numpy.ndarray
        Radial sum of FFT energy in different directions.

    Notes
    -----
    - The function applies `cv2.linearPolar` transformation.
    - The radial energy is computed by summing along the transformed polar axis.
    """
    h, w = fft_magnitude.shape
    centre = (w // 2, h // 2)

    max_radius = int(np.sqrt(centre[0] ** 2 + centre[1] ** 2))  # Compute max radius
    polar_image = cv2.linearPolar(fft_magnitude, centre, max_radius, cv2.WARP_FILL_OUTLIERS)

    radial_energy = np.sum(polar_image, axis=0)  # Sum along radius (different angles)

    return radial_energy

class LightningDataset(data.Dataset):
    def __init__(self, event_ids, file_path):
        self.event_ids = event_ids
        self.file_path = file_path

    def __len__(self):
        return len(self.event_ids)

    def __getitem__(self, idx):
        event_id = self.event_ids[idx]
        event = load_event(event_id, self.file_path, channel="all_images")

        vis = min_max_normalize(event["vis"])  # (384, 384, 36)
        ir069 = upsample(min_max_normalize(event["ir069"]))  # (192 -> 384, 192 -> 384, 36)
        ir107 = upsample(min_max_normalize(event["ir107"]))  # (192 -> 384, 192 -> 384, 36)
        vil = event["vil"] / 255.0  # Normalize uint8 to range [0,1]

        # Select a single time step from the 36 frames
        time_idx = np.random.randint(0, 36)

        input_tensor = np.stack([vis[:, :, time_idx], ir069[:, :, time_idx], ir107[:, :, time_idx]], axis=0)  # (3, 384, 384)
        target_tensor = vil[np.newaxis, :, :, time_idx]  # (1, 384, 384)

        return torch.tensor(input_tensor, dtype=torch.float32), torch.tensor(target_tensor, dtype=torch.float32)

def load_and_preprocess_test_storm(storm_id, file_path):
    """
    Load and preprocess storm data from an HDF5 file.

    Parameters:
    storm_id (str): The ID of the storm to load.
    file_path (str): The path to the HDF5 file containing the storm data.

    Returns:
    np.ndarray: A numpy array of shape (36, 3, 384, 384) containing the preprocessed storm data.
                The array contains 36 frames, each with 3 channels (VIS, IR069, IR107), and each
                channel is upsampled to 384x384 resolution.
    """
    with h5py.File(file_path, 'r') as f:
        event = {
            "vis": f[storm_id]["vis"][:],
            "ir069": f[storm_id]["ir069"][:],
            "ir107": f[storm_id]["ir107"][:]
        }

    # Preprocess inputs (min-max normalize and upsample IR channels)
    def min_max_normalize(img):
        return (img - img.min()) / (img.max() - img.min())

    def upsample(img):
        return cv2.resize(img, (384, 384), interpolation=cv2.INTER_CUBIC)

    vis = min_max_normalize(event["vis"])  # Normalize VIS
    ir069 = upsample(min_max_normalize(event["ir069"]))  # Normalize and upsample IR069
    ir107 = upsample(min_max_normalize(event["ir107"]))  # Normalize and upsample IR107

    # Prepare input tensors for all 36 frames and return shape (36, 3, 384, 384)
    vis = vis.transpose(2, 0, 1)  # (36, 384, 384)
    ir069 = ir069.transpose(2, 0, 1)  # (36, 384, 384)
    ir107 = ir107.transpose(2, 0, 1)  # (36, 384, 384)

    # Stack channels along the 2nd dimension
    return np.stack([vis, ir069, ir107], axis=1)  # (36, 3, 384, 384)

def replace_corrupted_data_test(original_h5_path, new_directory, corrupted_data):
    """
    Create a copy of the original data, replace corrupted frames with the second previous uncorrupted frame,
    and flag storms with all 36 frames corrupted (but do not remove them).
    """
    new_h5_path = copy_h5_file(original_h5_path, new_directory)
    fully_corrupted_storms = []

    with h5py.File(new_h5_path, 'r+') as f:
        for storm_id, bad_frames in list(corrupted_data.items()):
            print(f"Processing storm {storm_id}")
            vis_frames = f[storm_id]["vis"][:]
            no_valid_replacement_count = 0

            for frame_idx in bad_frames:
                # Find nearest uncorrupted frame
                left_idx, right_idx = frame_idx - 1, frame_idx + 1
                while left_idx >= 0 and left_idx in bad_frames:
                    left_idx -= 1
                while right_idx < vis_frames.shape[2] and right_idx in bad_frames:
                    right_idx += 1

                if left_idx >= 2:  # Ensure we have at least two valid frames before corruption
                    replacement_frame = vis_frames[:, :, left_idx - 2]  # Use the frame before the nearest uncorrupted one
                elif right_idx >= 3 and right_idx < vis_frames.shape[2]:
                    replacement_frame = vis_frames[:, :, right_idx - 2]  # Use the frame before the nearest right uncorrupted one
                else:
                    print(f"Warning: No valid replacement for frame {frame_idx} in storm {storm_id}")
                    no_valid_replacement_count += 1
                    continue

                # Replace corrupted frame in the copied file
                f[storm_id]["vis"][..., frame_idx] = replacement_frame

            # Check if all frames were corrupted
            if no_valid_replacement_count == 36:
                fully_corrupted_storms.append(storm_id)
                print(f"Warning: Storm {storm_id} has all 36 frames corrupted, but it will be kept.")

    print("Corrupted data replacement complete! New file saved at:", new_h5_path)
    return new_h5_path, fully_corrupted_storms