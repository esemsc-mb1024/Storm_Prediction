from huggingface_hub import hf_hub_download
import h5py
import pandas as pd
import os
import numpy as np
import torch

def load_data():
    """
    Downloads the necessary data files from the Hugging Face Hub and saves them to the local directory.
    This function downloads the following files:
    - "train.h5" from the repository "benmoseley/ese-dl-2024-25-group-project"
    - "events.csv" from the repository "benmoseley/ese-dl-2024-25-group-project"
    The files are saved in the "data" directory.
    Returns:
        None
    """
    hf_hub_download(repo_id="benmoseley/ese-dl-2024-25-group-project", filename="train.h5", repo_type="dataset", local_dir="data")
    hf_hub_download(repo_id="benmoseley/ese-dl-2024-25-group-project", filename="events.csv", repo_type="dataset", local_dir="data")
     
def load_events_metadata(file_path="data/events.csv"):
    """
    Load events metadata from a CSV file.

    This function attempts to load event metadata from a CSV file located at
    "data/events.csv". The CSV file is expected to have a column named 
    "start_utc" which will be parsed as dates.

    Returns:
        pd.DataFrame: A DataFrame containing the event metadata if the file 
        exists.
        None: If the file does not exist, returns None and prints an error 
        message.
    """
    if os.path.exists(file_path):
        df = pd.read_csv(file_path, parse_dates=["start_utc"])
        return df
    else:
        print(f"File {file_path} does not exist.")
        return None
    
def load_event(event_id, file_path, channel="vil"):
    """
    Load event data from an HDF5 file.

    This function attempts to load event data for a given event ID from an 
    HDF5 file specified by the file path.

    Args:
        event_id (str): The ID of the event to load.
        file_path (str): The path to the HDF5 file.

    Returns:
        np.ndarray: An array containing the event data if successful.
        None: If the file does not exist or the event ID is not found, returns 
        None and prints an error message.
    """
    if not os.path.exists(file_path):
        print(f"File {file_path} does not exist.")
        return None

    try:
        if channel == "vil":
            with h5py.File(file_path, 'r') as f:
                if event_id in f:
                    vil = f[event_id]["vil"][:]
                    return vil
                else:
                    print(f"Event ID {event_id} not found in file {file_path}.")
                    return None
        elif channel == "all":
            with h5py.File(file_path, 'r') as f:
                event = {
                    "vis": f[event_id]["vis"][:],   # (384, 384, 36) int16
                    "ir069": f[event_id]["ir069"][:],  # (192, 192, 36) int16
                    "ir107": f[event_id]["ir107"][:],  # (192, 192, 36) int16
                    "vil": f[event_id]["vil"][:],
                }

                # if for test do not have lght
                if "lght" in f[event_id]:
                    event["lght"] = f[event_id]["lght"][:]  # (N, 5) -> (time, lat, lon, x, y)

                return event
        elif channel == "all_images":
            with h5py.File(file_path, 'r') as f:
                event = {
                    "vis": f[event_id]["vis"][:],   # (384, 384, 36) int16
                    "ir069": f[event_id]["ir069"][:],  # (192, 192, 36) int16
                    "ir107": f[event_id]["ir107"][:],  # (192, 192, 36) int16
                    "vil": f[event_id]["vil"][:],
                }
                return event
        elif channel == "task1b":
            with h5py.File("data/repaired/train.h5", "r") as f:
                vis = np.array(f[id]["vis"])  # (384, 384, 36)
                ir069 = np.array(f[id]["ir069"])  # (384, 384, 36)
                ir107 = np.array(f[id]["ir107"])  # (384, 384, 36)
                vil = np.array(f[id]["vil"])  # (384, 384, 36)
            return vis, ir069, ir107, vil
            
    except Exception as e:
        print(f"An error occurred while loading the event: {e}")
        return None
    
def load_model(checkpoint_path, model, device='cuda'):
    """
    Load a model from a checkpoint.
 
    Parameters
    ----------
    checkpoint_path : str
        Path to the saved model checkpoint.
    model : torch.nn.Module
        Model architecture to load the weights into.
    device : str, optional
        Device to load the model onto (default is 'cuda').
 
    Returns
    -------
    torch.nn.Module
        The model with loaded weights.
    """
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()  # Set model to evaluation mode
    print(f"Model loaded from {checkpoint_path}")
    return model