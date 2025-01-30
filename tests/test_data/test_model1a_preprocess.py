import pytest
import numpy as np
import torch
from data.model1a_preprocess import LightningDataset
from unittest.mock import patch

# Create a mock function that returns a valid array
def mock_load_event(event_id, file_path):
    return np.random.rand(384, 384, 36).astype(np.float32)  # Dummy tensor

@pytest.fixture
def event_ids():
    return ["event1", "event2", "event3"]

def test_dataset_length(event_ids):
    dataset = LightningDataset(event_ids, "mock_path")
    assert len(dataset) == 3

@patch("data.model1a_preprocess.load_event", side_effect=mock_load_event)
def test_dataset_item_shape(mock_load):
    dataset = LightningDataset(["event1", "event2", "event3"], "mock_path")
    input_tensor, target_tensor = dataset[0]
    assert input_tensor.shape == (12, 1, 384, 384)
    assert target_tensor.shape == (12, 1, 384, 384)

@patch("data.model1a_preprocess.load_event", side_effect=mock_load_event)
def test_dataset_item_type(mock_load):
    dataset = LightningDataset(["event1", "event2", "event3"], "mock_path")
    input_tensor, target_tensor = dataset[0]
    assert isinstance(input_tensor, torch.Tensor)
    assert isinstance(target_tensor, torch.Tensor)

@patch("data.model1a_preprocess.load_event", side_effect=mock_load_event)
def test_dataset_normalization(mock_load):
    dataset = LightningDataset(["event1", "event2", "event3"], "mock_path")
    input_tensor, target_tensor = dataset[0]
    assert torch.all(input_tensor >= 0) and torch.all(input_tensor <= 1)
    assert torch.all(target_tensor >= 0) and torch.all(target_tensor <= 1)
