import numpy as np
import cv2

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