# import pytest
# import torch
# from unittest.mock import MagicMock
# from eval.model1a_eval import evaluate_model 

# @pytest.fixture
# def mock_model():
#     class MockModel(torch.nn.Module):
#         def forward(self, x):
#             return x  # Identity function for testing
#     return MockModel()

# @pytest.fixture
# def mock_test_loader():
#     data = torch.rand(5, 12, 1, 384, 384)  # 5 test samples
#     target = torch.rand(5, 12, 1, 384, 384)
#     dataset = list(zip(data, target))
#     return torch.utils.data.DataLoader(dataset, batch_size=2)

# def test_evaluate_model(mock_model, mock_test_loader):
#     predicted_frames, true_frames = evaluate_model(mock_model, mock_test_loader)
    
#     assert isinstance(predicted_frames, torch.Tensor)
#     assert isinstance(true_frames, torch.Tensor)
    
#     assert predicted_frames.shape == (5, 12, 1, 384, 384)
#     assert true_frames.shape == (5, 12, 1, 384, 384)