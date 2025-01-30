import pytest
import os
import pandas as pd
import numpy as np
import h5py
from unittest.mock import patch, MagicMock
from utils.data_loading import load_events_metadata, load_event

@pytest.fixture
def mock_hf_hub_download(monkeypatch):
    mock_download = MagicMock()
    monkeypatch.setattr("huggingface_hub.hf_hub_download", mock_download)
    return mock_download

def test_load_events_metadata(monkeypatch):
    mock_df = pd.DataFrame({"start_utc": pd.date_range("2023-01-01", periods=3)})
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: mock_df)
    monkeypatch.setattr(os.path, "exists", lambda x: True)
    
    df = load_events_metadata()
    assert isinstance(df, pd.DataFrame)
    assert "start_utc" in df.columns

def test_load_event(monkeypatch):
    mock_h5file = MagicMock()
    mock_h5file.__enter__.return_value = mock_h5file
    mock_h5file.__exit__.return_value = None
    mock_h5file.__contains__.side_effect = lambda key: key == "event1"
    mock_h5file.__getitem__.return_value = {"vil": np.random.rand(384, 384, 36)}
    
    monkeypatch.setattr(h5py, "File", lambda *args, **kwargs: mock_h5file)
    monkeypatch.setattr(os.path, "exists", lambda x: True)
    
    data = load_event("event1", "data/train.h5")
    assert isinstance(data, np.ndarray)
    assert data.shape == (384, 384, 36)
    
    data = load_event("event2", "data/train.h5")
    assert data is None
