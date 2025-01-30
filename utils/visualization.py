import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import distance
import os
import h5py
import PIL
import IPython

def visualize_predictions(sample_X, pred_Y, sample_Y):
    """
    Visualize the input, predicted, and true values.

    Parameters:
    sample_X (numpy.ndarray): The input samples.
    pred_Y (numpy.ndarray): The predicted values.
    sample_Y (numpy.ndarray): The true values.
    """
    fig, axes = plt.subplots(3, 12, figsize=(20, 5))

    for i in range(12):
        axes[0, i].imshow(sample_X[:, :, i, 0], cmap='jet')
        axes[0, i].axis('off')
        axes[0, i].set_title(f"Input {i+1}")

        axes[1, i].imshow(pred_Y[:, :, i, 0], cmap='jet')
        axes[1, i].axis('off')
        axes[1, i].set_title(f"Pred {i+1}")

        axes[2, i].imshow(sample_Y[:, :, i, 0], cmap='jet')
        axes[2, i].axis('off')
        axes[2, i].set_title(f"True {i+1}")

    plt.tight_layout()
    plt.show()

def visualize_model3(pred_csv_path, gt_csv_path):
    """
    Visualize the 3D scatter plot of predicted and ground truth data.

    Parameters:
    pred_csv_path (str): Path to the CSV file containing predicted data.
    gt_csv_path (str): Path to the CSV file containing ground truth data.
    """
    # Load the predicted data
    df_pred = pd.read_csv(pred_csv_path)
    df_gt = pd.read_csv(gt_csv_path)

    # Extract values
    t_pred, x_pred, y_pred = df_pred["t"].values, df_pred["x"].values, df_pred["y"].values
    t_gt, x_gt, y_gt = df_gt["t"].values, df_gt["x"].values, df_gt["y"].values

    # 3D scatter plot
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot predicted data (blue)
    ax.scatter(t_pred, x_pred, y_pred, c='blue', label="Pred", alpha=0.5, s=10)

    # Plot ground truth data (red)
    ax.scatter(t_gt, x_gt, y_gt, c='red', label="GT", alpha=0.5, s=10)

    # Labels
    ax.set_xlabel("time (s)")
    ax.set_ylabel("x")
    ax.set_zlabel("y")
    ax.set_title("3D Lightning Prediction vs. Ground Truth")

    ax.legend()
    plt.show()


def _make_gif(outfile, files, fps=10, loop=0):
    """
    Create a GIF from a list of image files.

    Parameters:
    outfile (str): The path where the output GIF will be saved.
    files (list): A list of file paths to the images to be included in the GIF.
    fps (int, optional): Frames per second for the GIF. Default is 10.
    loop (int, optional): Number of times the GIF should loop. Default is 0 (infinite loop).

    Returns:
    IPython.display.Image: An IPython Image object for displaying the GIF.
    """
    imgs = [PIL.Image.open(file) for file in files]
    imgs[0].save(fp=outfile, format='gif', append_images=imgs[1:], save_all=True, duration=int(1000/fps), loop=loop)
    im = IPython.display.Image(filename=outfile)
    im.reload()
    return im


def _load_vil_and_lightning(file_path, event_id, csv_path):
    """
    Load VIL (Vertically Integrated Liquid) and lightning data from an HDF5 file and a CSV file.

    Parameters:
    file_path (str): Path to the HDF5 file containing VIL and lightning data.
    event_id (str): Identifier for the specific event to load data for.
    csv_path (str): Path to the CSV file containing predicted lightning data.

    Returns:
    tuple: A tuple containing:
        - vil_data (numpy.ndarray): VIL data array of shape (384, 384, 36).
        - df_pred (pandas.DataFrame): DataFrame containing predicted lightning data (t, x, y).
        - lght_data (numpy.ndarray or None): Lightning data array of shape (N, 5) or None if not available.
    """
    with h5py.File(file_path, 'r') as file:
        vil_data = file[event_id]['vil'][:]  # (384, 384, 36)

        # Check if "lght" exists
        if "lght" in file[event_id]:
            lght_data = file[event_id]['lght'][:]  # (N, 5) -> (time t, lat, lon, x, y)
        else:
            lght_data = None  # No actual lightning data available

    # Load CSV predicted data
    if os.path.exists(csv_path):
        df_pred = pd.read_csv(csv_path)  # Predicted lightning (t, x, y)
    else:
        print(f"⚠️ Warning: Prediction file {csv_path} not found. Skipping event {event_id}.")
        return None, None, None  # Skip this event

    return vil_data, df_pred, lght_data


def generate_dual_vil_animation(file_path, event_id, csv_path, output_gif=True, save_gif=True):
    """
    Generates an animation comparing predicted and actual lightning data over VIL images.

    Parameters:
    file_path (str): Path to the file containing VIL and lightning data.
    event_id (str): Identifier for the event.
    csv_path (str): Path to the CSV file containing predicted lightning data.
    output_gif (bool, optional): Whether to generate a GIF. Defaults to True.
    save_gif (bool, optional): Whether to save the generated GIF. Defaults to True.

    Returns:
    str or None: Path to the generated GIF if output_gif is True, otherwise None.

    Notes:
    - The function creates a temporary directory to store frame images.
    - Euclidean distances between predicted and actual lightning points are computed for each frame.
    - The function cleans up temporary files after generating the GIF.
    - If no valid Euclidean distances are computed, a message is printed.
    """
    vil_data, df_pred, lght_data = _load_vil_and_lightning(file_path, event_id, csv_path)

    if vil_data is None:
        return None  # Skip this event if data is missing

    frame_files = []  # Store image files for each frame
    os.makedirs("temp", exist_ok=True)  # Create a temporary directory

    euclidean_distances = []  # Store Euclidean distances

    for frame_index in range(36):
        frame_time = frame_index * 300  # Calculate the center time of the frame (in seconds)

        # Select predicted lightning data for the frame
        pred_mask = (df_pred["t"] >= frame_time - 150) & (df_pred["t"] < frame_time + 150)
        pred_lightning = df_pred[pred_mask]  # Predicted lightning

        # Select actual lightning data if available
        if lght_data is not None:
            real_mask = (lght_data[:, 0] >= frame_time - 150) & (lght_data[:, 0] < frame_time + 150)
            real_lightning = lght_data[real_mask]  # Actual lightning
        else:
            real_lightning = None  # No actual lightning data for this frame

        # Compute Euclidean Distance
        if real_lightning is not None and not pred_lightning.empty:
            pred_points = pred_lightning[["x", "y"]].values
            actual_points = real_lightning[:, 3:5]  # Extract (x, y) from actual data

            distances = []
            for pred_point in pred_points:
                # Compute min Euclidean distance to actual points
                min_dist = np.min([distance.euclidean(pred_point, act_point) for act_point in actual_points])
                distances.append(min_dist)

            if distances:
                avg_distance = np.mean(distances)  # Mean distance for this frame
                euclidean_distances.append(avg_distance)

        # Plot VIL images
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))

        # Left: VIL + Predicted Lightning
        axs[0].imshow(vil_data[:, :, frame_index], vmin=0, vmax=255, cmap="turbo")
        axs[0].set_title(f"Predicted Lightning - Frame {frame_index} ({frame_time//60} min)")
        if not pred_lightning.empty:
            axs[0].scatter(pred_lightning["x"], pred_lightning["y"], marker="x", s=50, c="blue", label="Predicted")
        axs[0].set_xlim(0, 384)
        axs[0].set_ylim(384, 0)
        axs[0].axis("off")

        # Right: VIL + Actual Lightning (or empty if lght_data is None)
        axs[1].imshow(vil_data[:, :, frame_index], vmin=0, vmax=255, cmap="turbo")
        axs[1].set_xlim(0, 384)
        axs[1].set_ylim(384, 0)
        axs[1].axis("off")

        # Save the frame
        frame_file = f"temp/{event_id}_frame_{frame_index}.png"
        plt.savefig(frame_file, bbox_inches="tight", dpi=100)
        plt.close()
        frame_files.append(frame_file)

    # Generate GIF
    gif_file = f"{event_id}_dual_vil.gif"
    if output_gif:
        gif = _make_gif(gif_file, frame_files)
        if not save_gif:
            os.remove(gif_file)
    else:
        gif = None

    # Clean up temporary files
    for f in frame_files:
        os.remove(f)

    # Compute overall Euclidean distance
    if euclidean_distances:
        avg_euclidean_distance = np.mean(euclidean_distances)
        print(f"Average Euclidean Distance for {event_id}: {avg_euclidean_distance:.2f} pixels")
    else:
        print(f"No valid Euclidean Distance computed for {event_id}.")

    return gif