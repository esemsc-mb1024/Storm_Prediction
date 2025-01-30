from utils.data_loading import load_event

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
import time
from tqdm import tqdm

class LightningDataset(data.Dataset):
    """
    A PyTorch Dataset for loading and preprocessing lightning event data.

    Args:
        event_ids (list): List of event identifiers.
        file_path (str): Path to the dataset files.

    Attributes:
        sequence_length (int): Number of input time steps.
        future_length (int): Number of future time steps to predict.

    Methods:
        __len__():
            Returns the number of events in the dataset.
        
        __getitem__(idx):
            Retrieves a sample from the dataset, processes it, and returns input-target pairs.

            Args:
                idx (int): Index of the sample to retrieve.

            Returns:
                tuple: A tuple containing:
                    - input_tensor (torch.Tensor): Tensor of shape (12, 1, 384, 384), representing input frames.
                    - target_tensor (torch.Tensor): Tensor of shape (12, 1, 384, 384), representing future frames.
    """
    def __init__(self, event_ids, file_path):
        self.event_ids = event_ids
        self.file_path = file_path
        self.sequence_length = 12
        self.future_length = 12

    def __len__(self):
        return len(self.event_ids)

    def __getitem__(self, idx):
        event_id = self.event_ids[idx]
        vil = load_event(event_id, self.file_path)  # shape: (384, 384, 36)

        # Min-Max normalization
        vil = (vil - np.min(vil)) / (np.max(vil) - np.min(vil) + 1e-5)

        # Ensure the time series has enough frames
        max_start = 36 - (self.sequence_length + self.future_length)
        start_idx = np.random.randint(0, max_start)

        # Select `vil` as input (first 12 frames)
        input_tensor = vil[:, :, start_idx:start_idx + self.sequence_length]  # (384, 384, 12)

        # Target data: future 12 frames `vil`
        target_tensor = vil[:, :, start_idx + self.sequence_length:start_idx + self.sequence_length + self.future_length]  # (384, 384, 12)

        # Reshape: (sequence_length, 1, height, width) => (12, 1, 384, 384)
        input_tensor = input_tensor.transpose(2, 0, 1)[np.newaxis, :, :, :]
        input_tensor = input_tensor.transpose(1, 0, 2, 3)  # (12, 1, 384, 384)

        target_tensor = target_tensor.transpose(2, 0, 1)[np.newaxis, :, :, :]
        target_tensor = target_tensor.transpose(1, 0, 2, 3)  # (12, 1, 384, 384)

        return torch.tensor(input_tensor, dtype=torch.float32), torch.tensor(target_tensor, dtype=torch.float32)