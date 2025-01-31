from utils.data_loading import load_event
from data.preprocess import copy_h5_file

import numpy as np
from collections import defaultdict
import cv2
import h5py

def preprocess_event(event):
    """
    Preprocess images and lightning data with float-coordinate storage.

    Parameters:
    event (dict): A dictionary containing event data with the following keys:
        - "vis" (np.ndarray): Visible images array.
        - "vil" (np.ndarray): Vertical Integrated Liquid images array.
        - "ir069" (np.ndarray): Infrared 069 images array.
        - "ir107" (np.ndarray): Infrared 107 images array.
        - "lght" (np.ndarray, optional): Lightning data array with columns representing time, x, y, float x, and float y.

    Returns:
    tuple: A tuple containing:
        - images (np.ndarray): Stacked images array of shape (384, 384, 36, 4).
        - time_grid (np.ndarray or None): Normalized time values grid of shape (384, 384, 36) if lightning data exists, otherwise None.
        - lightning_map (defaultdict or None): A defaultdict containing lists of float coordinates for lightning data if it exists, otherwise None.
    """
    # Normalize all images
    vis = event["vis"].astype(np.float32) / 255.0
    vil = event["vil"].astype(np.float32) / 255.0
    ir069 = (event["ir069"].astype(np.float32) - (-8000)) / (8000 - (-1000))  # Normalize IR069
    ir107 = (event["ir107"].astype(np.float32) - (-7000)) / (2000 - (-7000))  # Normalize IR107

    # Upsample IR images to match (384, 384, 36)
    ir069_resized = np.array([cv2.resize(ir069[:, :, i], (384, 384), interpolation=cv2.INTER_CUBIC) for i in range(36)])
    ir107_resized = np.array([cv2.resize(ir107[:, :, i], (384, 384), interpolation=cv2.INTER_CUBIC) for i in range(36)])

    # Transpose to (384, 384, 36)
    ir069_resized = np.transpose(ir069_resized, (1, 2, 0))
    ir107_resized = np.transpose(ir107_resized, (1, 2, 0))

    # Stack images along the channel dimension -> (384, 384, 36, 4)
    images = np.stack([vis, ir069_resized, ir107_resized, vil], axis=-1)

    # Check if lightning data exists (lght)
    if event.get("lght") is not None:
        lightning_map = defaultdict(list)  # Store list of float coordinates
        time_grid = np.zeros((384, 384, 36))  # Store normalized time values

        for i in range(event["lght"].shape[0]):
            t_actual = event["lght"][i, 0]  # Actual time (seconds)
            x_float, y_float = event["lght"][i, 3], event["lght"][i, 4]  # Float x, y
            x_int, y_int = int(x_float), int(y_float)  # Convert to integer pixel index

            for frame_index in range(36):
                frame_time = frame_index * 300
                if (frame_time - 150) <= t_actual < (frame_time + 150):
                    t_normalized = (t_actual - (frame_time - 150)) / 300
                    t_normalized = max(0, min(1, t_normalized))

                    if 0 <= x_int < 384 and 0 <= y_int < 384:
                        time_grid[y_int, x_int, frame_index] = t_normalized  # Store time info
                        lightning_map[(x_int, y_int, frame_index)].append((x_float, y_float))  # Store float points

        return images, time_grid, lightning_map  # Return images, time grid, and float coordinate storage
    else:
        print("No lightning data available.")
        return images, None, None  # Only return images, no lightning map
    
def generate_training_data(file_path, num_events=20):
    """
    Generates training data for storm prediction model.

    Parameters:
    file_path (str): Path to the HDF5 file containing event data.
    num_events (int): Number of events to process. Default is 20.

    Returns:
    tuple: A tuple containing:
        - X (numpy.ndarray): Array of shape (num_events*36, 384, 384, 4) containing VIL frames.
        - Y (numpy.ndarray): Array of shape (num_events*36, 384, 384, 1) containing time maps.
        - float_data (list): List of dictionaries containing lightning map data for each event.
    """
    X, Y, float_data = [], [], []

    with h5py.File(file_path, 'r') as f:
        event_ids = list(f.keys())[:num_events]

    for event_id in event_ids:
        images, time_grid, lightning_map = preprocess_event(load_event(event_id, file_path, channel="all"))

        for t in range(36):
            X.append(images[:, :, t, :])  # Get VIL frame
            Y.append(time_grid[:, :, t])  # Get time map
            float_data.append(lightning_map)  # Store float coordinate dictionary

    X = np.array(X)
    Y = np.array(Y)

    return X.reshape(-1, 384, 384, 4), Y.reshape(-1, 384, 384, 1), float_data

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