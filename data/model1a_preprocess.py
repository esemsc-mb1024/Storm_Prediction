from data.preprocess import normalize_data, resize_data
from utils.data_loading import load_event

import numpy as np
from sklearn.model_selection import train_test_split

def prepare_data(event_ids_chunk, file_path='data/train.h5', input_frames=12, output_frames=12, stride=2):
    """
    Prepares the input and output data for the model by processing event data.

    Args:
        event_ids_chunk (list): List of event IDs to process.
        file_path (str, optional): Path to the data file. Defaults to 'data/train.h5'.
        input_frames (int, optional): Number of input frames. Defaults to 12.
        output_frames (int, optional): Number of output frames. Defaults to 12.
        stride (int, optional): Stride for sliding window. Defaults to 2.

    Returns:
        tuple: A tuple containing:
            - X (numpy.ndarray): Processed input data of shape (batch_size, time_steps, height, width, 1).
            - Y (numpy.ndarray): Processed output data of shape (batch_size, time_steps, height, width, 1).
    """
    X, Y = [], []
    for event_id in event_ids_chunk:
        event_data = load_event(event_id, file_path)  # (384, 384, 36)
        event_data = resize_data(event_data)  # (192, 192, 36)
        event_data = normalize_data(event_data)  # 归一化

        for i in range(0, event_data.shape[-1] - (input_frames + output_frames) + 1, stride):
            X.append(event_data[..., i:i+input_frames])
            Y.append(event_data[..., i+input_frames:i+input_frames+output_frames])

    X, Y = np.array(X), np.array(Y)

    X = np.expand_dims(np.transpose(X, (0, 1, 2, 3)), axis=-1)  # (batch_size, time_steps, height, width, 1)
    Y = np.expand_dims(np.transpose(Y, (0, 1, 2, 3)), axis=-1)

    return X, Y

def train_generator(train_ids, batch_size):
    """
    Generator function for training data.

    Args:
        train_ids (list): List of training event IDs.
        batch_size (int): Size of each batch.

    Yields:
        tuple: A tuple containing a batch of input data and corresponding output data.
    """
    for i in range(0, len(train_ids), batch_size):
        event_ids_chunk = train_ids[i:i+batch_size]
        yield prepare_data(event_ids_chunk)

def val_generator(val_ids, batch_size):
    """
    Generator function for validation data.

    Args:
        val_ids (list): List of validation event IDs.
        batch_size (int): Size of each batch.

    Yields:
        tuple: A tuple containing a batch of input data and corresponding output data.
    """
    for i in range(0, len(val_ids), batch_size):
        event_ids_chunk = val_ids[i:i+batch_size]
        yield prepare_data(event_ids_chunk)

def test_generator(test_ids, batch_size):
    """
    Generator function for test data.

    Args:
        test_ids (list): List of test event IDs.
        batch_size (int): Size of each batch.

    Yields:
        tuple: A tuple containing a batch of input data and corresponding output data.
    """
    for i in range(0, len(test_ids), batch_size):
        event_ids_chunk = test_ids[i:i+batch_size]
        yield prepare_data(event_ids_chunk)

