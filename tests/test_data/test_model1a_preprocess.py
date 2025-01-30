# import pytest
# import numpy as np
# from unittest.mock import patch
# from data.model1a_preprocess import prepare_data, train_generator, val_generator, test_generator

# @pytest.fixture
# def event_ids():
#     return ["event1", "event2", "event3"]

# @pytest.fixture
# def batch_size():
#     return 2

# # Mock function for load_event

# def mock_load_event(event_id):
#     return np.random.rand(384, 384, 36).astype(np.float32) if event_id else None

# @patch("utils.data_loading.load_event", side_effect=mock_load_event)
# @patch("data.preprocess.resize_data", side_effect=lambda x: np.random.rand(192, 192, 36).astype(np.float32) if x is not None else None)
# @patch("data.preprocess.normalize_data", side_effect=lambda x: x / (np.max(x) + 1e-5) if x is not None else None)
# def test_prepare_data(mock_load, mock_resize, mock_norm, event_ids):
#     X, Y = prepare_data(event_ids)
#     assert X is not None and Y is not None
#     assert X.shape[-3:] == (192, 192, 1)
#     assert Y.shape[-3:] == (192, 192, 1)

# @patch("utils.data_loading.load_event", side_effect=mock_load_event)
# @patch("data.preprocess.resize_data", side_effect=lambda x: np.random.rand(192, 192, 36).astype(np.float32))
# @patch("data.preprocess.normalize_data", side_effect=lambda x: x / (np.max(x) + 1e-5))
# def test_train_generator(mock_load, mock_resize, mock_norm, event_ids, batch_size):
#     X, Y = next(train_generator(event_ids, batch_size))
#     assert X is not None and Y is not None
#     assert X.shape[-3:] == (192, 192, 1)
#     assert Y.shape[-3:] == (192, 192, 1)

# @patch("utils.data_loading.load_event", side_effect=mock_load_event)
# @patch("data.preprocess.resize_data", side_effect=lambda x: np.random.rand(192, 192, 36).astype(np.float32))
# @patch("data.preprocess.normalize_data", side_effect=lambda x: x / (np.max(x) + 1e-5))
# def test_val_generator(mock_load, mock_resize, mock_norm, event_ids, batch_size):
#     X, Y = next(val_generator(event_ids, batch_size))
#     assert X is not None and Y is not None
#     assert X.shape[-3:] == (192, 192, 1)
#     assert Y.shape[-3:] == (192, 192, 1)

# @patch("utils.data_loading.load_event", side_effect=mock_load_event)
# @patch("data.preprocess.resize_data", side_effect=lambda x: np.random.rand(192, 192, 36).astype(np.float32))
# @patch("data.preprocess.normalize_data", side_effect=lambda x: x / (np.max(x) + 1e-5))
# def test_test_generator(mock_load, mock_resize, mock_norm, event_ids, batch_size):
#     X, Y = next(test_generator(event_ids, batch_size))
#     assert X is not None and Y is not None
#     assert X.shape[-3:] == (192, 192, 1)
#     assert Y.shape[-3:] == (192, 192, 1)
