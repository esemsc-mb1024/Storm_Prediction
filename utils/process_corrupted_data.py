import shutil
import os
import h5py
import numpy as np
import pandas as pd
import scipy

def copy_h5_file(original_path, new_directory):
    """Copy the original HDF5 file to a new directory without modifying the original data."""
    if not os.path.exists(new_directory):
        os.makedirs(new_directory)

    new_h5_path = os.path.join(new_directory, os.path.basename(original_path))
    shutil.copy2(original_path, new_h5_path)
    return new_h5_path

def replace_corrupted_data(original_h5_path, new_directory, corrupted_data):
    """Create a copy of the original data, replace corrupted frames with the second previous uncorrupted frame, remove fully corrupted storms, and save in a new directory."""
    new_h5_path = copy_h5_file(original_h5_path, new_directory)
    fully_corrupted_storms = []

    with h5py.File(new_h5_path, 'r+') as f:
        for storm_id, bad_frames in list(corrupted_data.items()):
            # print(f"Processing storm {storm_id}")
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
                    # print(f"Warning: No valid replacement for frame {frame_idx} in storm {storm_id}")
                    no_valid_replacement_count += 1
                    continue

                # Replace corrupted frame in the copied file
                f[storm_id]["vis"][..., frame_idx] = replacement_frame

            if no_valid_replacement_count == 36:
                fully_corrupted_storms.append(storm_id)
                # print(f"Warning: Storm {storm_id} has all 36 frames corrupted and will be removed.")
                del f[storm_id]  # Remove the storm from the dataset

    print("Corrupted data replacement complete! New file saved at:", new_h5_path)
    return new_h5_path, fully_corrupted_storms

def is_corrupted(image, energy_threshold=7e7):
    """
    Detects corrupted images based on FFT energy at angle 0° (horizontal direction).

    Parameters
    ----------
    image : np.ndarray
        Input grayscale image.
    energy_threshold : float, optional
        Threshold for distinguishing corrupted vs. non-corrupted images.

    Returns
    -------
    bool
        True if the image is likely corrupted, False otherwise.
    float
        FFT energy at angle 0°.
    """

    # Compute FFT magnitude spectrum and shift center
    fft_magnitude = np.abs(scipy.fftpack.fft2(image))
    fft_magnitude = np.fft.fftshift(fft_magnitude)

    # Extract FFT energy along angle 0° (horizontal axis)
    h, w = image.shape
    mid_h = h // 2
    horizontal_energy_0 = np.sum(fft_magnitude[mid_h, :])  # Sum across the middle horizontal row

    # Classify as corrupted if energy is below the threshold
    is_corrupt = horizontal_energy_0 < energy_threshold

    return is_corrupt

def detect_corrupted_frames(csv_path, h5_path):
    """Iterate over all storm events from CSV and detect corrupted frames in HDF5."""
    df = pd.read_csv(csv_path)
    unique_storm_ids = df["id"].unique()

    corrupted_data = {}

    with h5py.File(h5_path, 'r') as f:
        for idx, storm_id in enumerate(unique_storm_ids):
            if storm_id in f:
                vis_frames = f[storm_id]["vis"][:]
                bad_frames = [i for i in range(vis_frames.shape[2]) if is_corrupted(vis_frames[:, :, i])]
                if bad_frames:
                    corrupted_data[storm_id] = bad_frames
            else:
                print(f"Warning: {storm_id} not found in HDF5 file.")

    return corrupted_data