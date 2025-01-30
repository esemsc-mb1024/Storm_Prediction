import pytest
import numpy as np
import matplotlib.pyplot as plt
from unittest.mock import patch
from utils.visualization import visualize_predictions 

@pytest.fixture
def mock_data():
    batch_size, num_frames, channels, height, width = 10, 12, 1, 64, 64
    true_frames = np.random.rand(batch_size, num_frames, channels, height, width)
    predicted_frames = np.random.rand(batch_size, num_frames, channels, height, width)
    return true_frames, predicted_frames

@patch("matplotlib.pyplot.show")
def test_visualize_predictions(mock_show, mock_data):
    true_frames, predicted_frames = mock_data
    
    visualize_predictions(true_frames, predicted_frames, num_frames=12, sample_index=6)
    
    assert mock_show.called
