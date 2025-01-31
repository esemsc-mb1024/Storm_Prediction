import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import distance
import os
import h5py
import PIL
import IPython
import cv2
import scipy
from scipy.fftpack import fftshift

from data.model2_preprocess import fft_polar_transform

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

def load_vis(event_id, file_path):
    """Load VIS frames for a specific event."""
    with h5py.File(file_path, 'r') as f:
        vis_frames = f[event_id]["vis"][:]
    return vis_frames

def plot_vis_frames(event_id, file_path):
    """
    Plots visualization frames for a given event.
    Parameters:
    event_id (int): The ID of the event to load visualization frames for.
    file_path (str): The path to the file containing the visualization data.
    Returns:
    None
    """
    vis_frames = load_vis(event_id, file_path)
    num_frames = vis_frames.shape[2]  # Number of frames

    fig, axes = plt.subplots(6, 6, figsize=(15, 15))

    for i in range(num_frames):
        row, col = divmod(i, 6)
        axes[row, col].imshow(vis_frames[:, :, i], cmap='gray')
        axes[row, col].set_title(f"Frame {i+1}")
        axes[row, col].axis("off")

    # Turn off remaining empty subplots
    for i in range(num_frames, 36):
        row, col = divmod(i, 6)
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()

def plot_visible_light_dataset(dataset, num_images=16, images_per_row=8, device = ''):
    """
    Plots a grid of visible light (VIS) images collected directly from a dataset.

    Args:
        dataset: PyTorch dataset containing the data.
        num_images: Total number of visible light images to display (default: 16).
        images_per_row: Number of images per row in the grid (default: 8).
        device: Device where tensors are located ('cuda' or 'cpu').

    Returns:
        None
    """
    collected_images = []  # List to collect images

    for i in range(num_images):
        # Get a sample from the dataset
        inputs, _ = dataset[i]  # Extract inputs (ignore targets)
        inputs = inputs.to(device)  # Move to device

        # Extract the visible light channel (channel 0)
        x_vis = inputs[0, :, :]  # Shape: [height, width]
        collected_images.append(x_vis.cpu())  # Add to the collection

    # Determine the number of rows
    num_rows = (num_images + images_per_row - 1) // images_per_row  # Ceiling division

    # Plot the visible light images in a grid
    fig, axes = plt.subplots(num_rows, images_per_row, figsize=(15, 5 * num_rows))
    axes = axes.flatten()  # Flatten the axes for easier indexing

    for i, ax in enumerate(axes):
        if i < len(collected_images):
            vis_image = collected_images[i].numpy()  # Convert to numpy for plotting
            ax.imshow(vis_image, cmap='gray')
            ax.axis('off')
            ax.set_title(f"Image {i+1}")
        else:
            # Hide empty subplots
            ax.axis('off')

    plt.tight_layout()
    plt.show()

def plot_fft_spectrum(image):
    """
    Computes and plots the FFT magnitude spectrum of an image.

    This function visualizes an image and its FFT spectrum to help detect
    artifacts such as stripes or abnormal patterns in the frequency domain.

    Parameters
    ----------
    image : numpy.ndarray
        The input grayscale image.

    Returns
    -------
    None

    Notes
    -----
    - The FFT magnitude spectrum is shifted to center the low frequencies.
    - The magnitude spectrum is displayed in log scale using `log1p` for better contrast.
    """
    fft_magnitude = np.abs(scipy.fftpack.fft2(image))
    fft_magnitude = np.fft.fftshift(fft_magnitude)  # Center FFT

    plt.figure(figsize=(6, 3))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(np.log1p(fft_magnitude), cmap="inferno")
    plt.title("FFT Spectrum (Log Scale)")
    plt.axis("off")

    plt.show()

def plot_fft_polar(image):
    """
    Computes and visualizes the FFT spectrum in polar coordinates.

    This function helps identify directional artifacts in an image
    by plotting its frequency distribution in polar space.

    Parameters
    ----------
    image : numpy.ndarray
        The input grayscale image.

    Returns
    -------
    numpy.ndarray
        The computed radial energy from the polar FFT transform.

    Notes
    -----
    - The function first computes the 2D FFT of the image.
    - It then converts the FFT spectrum into polar coordinates.
    - The plot consists of three subplots: the original image, the FFT spectrum, and the radial energy distribution.
    """
    fft_magnitude = np.abs(scipy.fftpack.fft2(image))
    fft_magnitude = np.fft.fftshift(fft_magnitude)

    radial_energy = fft_polar_transform(fft_magnitude)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(np.log1p(fft_magnitude), cmap="inferno")
    plt.title("FFT Spectrum (Log Scale)")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.plot(radial_energy)
    plt.title("FFT Radial Energy")
    plt.xlabel("Angle")
    plt.ylabel("Energy")

    plt.show()

    return radial_energy

def plot_corrupted_vis_frames(corrupted_data, file_path, images_per_row=6):
    """
    Plots the corrupted VIS frames identified from the detect_corrupted_frames function.

    Parameters
    ----------
    corrupted_data : list
        List of storm IDs and corresponding corrupted frame indices.
    file_path : str
        Path to the HDF5 file containing VIS frames.
    images_per_row : int, optional
        Number of images per row in the grid (default: 6).

    Returns
    -------
    None
    """
    for storm_entry in corrupted_data:
        storm_id = storm_entry[0]
        corrupted_frames = storm_entry[1:]

        print(f"Plotting corrupted frames for Storm {storm_id}...")

        with h5py.File(file_path, 'r') as f:
            if storm_id in f:
                vis_frames = f[storm_id]["vis"][:]

                # Determine the number of rows needed
                num_images = len(corrupted_frames)
                num_rows = (num_images + images_per_row - 1) // images_per_row

                fig, axes = plt.subplots(num_rows, images_per_row, figsize=(15, 5 * num_rows))
                axes = np.array(axes).flatten()  # Flatten axes for easier indexing

                for idx, frame_idx in enumerate(corrupted_frames):
                    if frame_idx < vis_frames.shape[2]:  # Ensure index is within bounds
                        axes[idx].imshow(vis_frames[:, :, frame_idx], cmap='gray')
                        axes[idx].set_title(f"Storm {storm_id} - Frame {frame_idx}")
                        axes[idx].axis("off")

                # Hide unused subplots
                for idx in range(len(corrupted_frames), len(axes)):
                    axes[idx].axis("off")

                plt.tight_layout()
                plt.show()
            else:
                print(f"Warning: {storm_id} not found in HDF5 file.")

def plot_predictions_for_storm(predictions_dir, index):
    """
    Plots the predicted VIL (Vertically Integrated Liquid) frames for a specific storm.

    Args:
        predictions_dir (str): The directory containing the prediction files.
        index (int): The index of the prediction file to plot.

    Returns:
        None

    Raises:
        ValueError: If the provided index is out of range.

    The function loads the prediction file specified by the index, which is expected to be a NumPy array
    with shape (384, 384, 36). It then plots the 36 frames in a 6x6 grid using matplotlib.
    """
    # Get the list of prediction files
    prediction_files = sorted(os.listdir(predictions_dir))

    if index >= len(prediction_files):
        print(f"Invalid index. There are only {len(prediction_files)} prediction files.")
        return

    # Select the prediction file based on the index
    selected_file = prediction_files[index]
    predictions = np.load(os.path.join(predictions_dir, selected_file))  # Shape: (384, 384, 36)

    # Plot 36 frames in a 6x6 grid
    fig, axes = plt.subplots(6, 6, figsize=(12, 12))
    fig.suptitle(f"Predicted VIL Frames for Storm: {selected_file}", fontsize=16)

    for i in range(6):
        for j in range(6):
            frame_idx = i * 6 + j  # Frame index (0 to 35)
            axes[i, j].imshow(predictions[:, :, frame_idx], cmap='turbo')
            axes[i, j].set_title(f"Frame {frame_idx+1}", fontsize=8)
            axes[i, j].axis('off')  # Hide axes for a cleaner plot

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit title
    plt.show()
