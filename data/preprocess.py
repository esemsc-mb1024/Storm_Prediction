import numpy as np
import cv2
import h5py
import pandas as pd
import os
import shutil
import scipy

def normalize_data(data):
    """
    Normalize the input data to a range between 0 and 1.

    Parameters:
    data (numpy.ndarray): The input data to be normalized.

    Returns:
    numpy.ndarray: The normalized data with values between 0 and 1.
    """
    min_val, max_val = np.min(data), np.max(data)
    return (data - min_val) / (max_val - min_val + 1e-6)

def resize_data(data, target_size=(192, 192)):
    """
    Resize the input data to the target size.

    Parameters:
    data (numpy.ndarray): The input data to be resized. Expected to be a 3D array.
    target_size (tuple): The desired output size as a tuple (height, width). Default is (192, 192).

    Returns:
    numpy.ndarray: The resized data with the same number of channels as the input.
    """

    resized = np.zeros((target_size[0], target_size[1], data.shape[-1]))
    for i in range(data.shape[-1]):
        resized[:, :, i] = cv2.resize(data[:, :, i], target_size, interpolation=cv2.INTER_LINEAR)
    return resized

def min_max_normalize(img):
    """
    Applies min-max normalization to an image.

    Parameters
    ----------
    img : numpy.ndarray
        Input image.

    Returns
    -------
    numpy.ndarray
        Normalized image.
    """
    return (img - img.min()) / (img.max() - img.min())


def detect_corrupted_frames(csv_path, h5_path):
    """
    Identifies corrupted frames in storm event data based on predefined criteria.

    This function reads a list of storm event IDs from a CSV file and searches 
    for corrupted frames within an associated HDF5 dataset.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file containing storm event IDs.
    h5_path : str
        Path to the HDF5 file containing storm event data.

    Returns
    -------
    list
        A list where each entry is a list containing a storm ID and the indices of its corrupted frames.

    Notes
    -----
    - The function checks only the first 50 unique storm IDs from the CSV file.
    - Corruption detection is performed using the `is_corrupted` function.
    - Prints warnings if an event ID is not found in the HDF5 file.
    """
    """Iterate over all storm events from CSV and detect corrupted frames in HDF5."""
    df = pd.read_csv(csv_path)
    unique_storm_ids = df["id"].unique()[:10]

    corrupted_data = []

    with h5py.File(h5_path, 'r') as f:
        for idx, storm_id in enumerate(unique_storm_ids):
            print(f"Processing {idx+1}/{len(unique_storm_ids)}: {storm_id}")
            if storm_id in f:
                vis_frames = f[storm_id]["vis"][:]
                bad_frames = [i for i in range(vis_frames.shape[2]) if is_corrupted(vis_frames[:, :, i])]
                if bad_frames:
                    corrupted_data.append([storm_id] + bad_frames)
            else:
                print(f"Warning: {storm_id} not found in HDF5 file.")

    for entry in corrupted_data:
        print(entry)

    return corrupted_data


def is_corrupted(image, energy_threshold=1.1e7):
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

    fft_magnitude = np.abs(scipy.fftpack.fft2(image))
    fft_magnitude = np.fft.fftshift(fft_magnitude)

    h, w = image.shape # Extract FFT energy along angle 0° (horizontal axis)
    mid_h = h // 2
    horizontal_energy_0 = np.sum(fft_magnitude[mid_h, :])  # Sum across the middle horizontal row

    is_corrupt = horizontal_energy_0 < energy_threshold # Classify as corrupted if energy is below the threshold

    return is_corrupt


def copy_h5_file(original_path, new_directory):
    """
    Copy the original HDF5 file to a new directory without modifying the original data.

    Parameters:
    original_path (str): The file path of the original HDF5 file.
    new_directory (str): The directory where the HDF5 file should be copied to.

    Returns:
    str: The file path of the copied HDF5 file in the new directory.
    """
    if not os.path.exists(new_directory):
        os.makedirs(new_directory)

    new_h5_path = os.path.join(new_directory, os.path.basename(original_path))
    shutil.copy2(original_path, new_h5_path)
    return new_h5_path

def replace_corrupted_data(original_h5_path, new_directory, corrupted_data):
    """
    Replace corrupted data in an HDF5 file with valid frames and save the modified data to a new directory.
    This function detects corrupted frames in storm event data stored in an HDF5 file, replaces the corrupted frames
    with the second previous uncorrupted frame, and removes storms that are fully corrupted. The modified data is saved
    in a new HDF5 file in the specified directory.
    Parameters:
        original_h5_path (str): Path to the original HDF5 file containing storm event data.
        new_directory (str): Directory where the new HDF5 file with replaced data will be saved.
        corrupted_data (dict): Dictionary containing storm IDs as keys and lists of corrupted frame indices as values.
    Returns:
        tuple: A tuple containing the path to the new HDF5 file and a list of fully corrupted storms that were removed.
    """
    def detect_corrupted_frames(csv_path, h5_path):
        """Iterate over all storm events from CSV and detect corrupted frames in HDF5."""
        df = pd.read_csv(csv_path)
        unique_storm_ids = df["id"].unique()

        corrupted_data = {}

        with h5py.File(h5_path, 'r') as f:
            for idx, storm_id in enumerate(unique_storm_ids):
                print(f"Processing {idx+1}/{len(unique_storm_ids)}: {storm_id}")
                if storm_id in f:
                    vis_frames = f[storm_id]["vis"][:]
                    bad_frames = [i for i in range(vis_frames.shape[2]) if is_corrupted(vis_frames[:, :, i])]
                    if bad_frames:
                        corrupted_data[storm_id] = bad_frames
                else:
                    print(f"Warning: {storm_id} not found in HDF5 file.")

        return corrupted_data

    # Example usage
    csv_path = "data/events.csv"  # Path to the CSV file
    h5_path = "data/train.h5"  # Path to the HDF5 file
    corrupted_data = detect_corrupted_frames(csv_path, h5_path)
  
    """Create a copy of the original data, replace corrupted frames with the second previous uncorrupted frame, remove fully corrupted storms, and save in a new directory."""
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

            if no_valid_replacement_count == 36:
                fully_corrupted_storms.append(storm_id)
                print(f"Warning: Storm {storm_id} has all 36 frames corrupted and will be removed.")
                del f[storm_id]  # Remove the storm from the dataset

    print("Corrupted data replacement complete! New file saved at:", new_h5_path)
    return new_h5_path, fully_corrupted_storms