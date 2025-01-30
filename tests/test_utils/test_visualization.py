import pytest
import numpy as np
import matplotlib.pyplot as plt
from unittest.mock import patch
from utils.visualization import visualize_predictions 

@pytest.fixture
def mock_data():
    batch_size, num_frames, channels, height, width = 10, 12, 1, 64, 64
    true_frames = np.random.rand(batch_size, height, width, num_frames, channels)
    predicted_frames = np.random.rand(batch_size, height, width, num_frames, channels)
    input_frames = np.random.rand(batch_size, height, width, num_frames, channels)
    return input_frames, predicted_frames, true_frames

@patch("matplotlib.pyplot.show")
def test_visualize_predictions(mock_show, mock_data):
    input_frames, predicted_frames, true_frames = mock_data

    # Select a sample from the batch (e.g., index 6)
    sample_index = 6
    visualize_predictions(
        input_frames[sample_index], 
        predicted_frames[sample_index], 
        true_frames[sample_index]
    )

    assert mock_show.called

