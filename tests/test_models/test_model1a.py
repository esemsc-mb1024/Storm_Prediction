import pytest
import torch
from models.model1a import SimpleConvLSTM, SimpleConvLSTMCell

@pytest.fixture
def mock_convlstm_cell():
    return SimpleConvLSTMCell(input_channels=1, hidden_channels=16, kernel_size=3)

@pytest.fixture
def mock_convlstm():
    return SimpleConvLSTM(input_channels=1, hidden_channels=16, kernel_size=3, output_channels=1)

def test_convlstm_cell_forward(mock_convlstm_cell):
    batch_size, channels, height, width = 2, 1, 64, 64
    x = torch.rand(batch_size, channels, height, width)
    h_prev = torch.zeros(batch_size, 16, height, width)
    c_prev = torch.zeros(batch_size, 16, height, width)
    
    h_t, c_t = mock_convlstm_cell(x, (h_prev, c_prev))
    
    assert h_t.shape == (batch_size, 16, height, width)
    assert c_t.shape == (batch_size, 16, height, width)
    assert isinstance(h_t, torch.Tensor)
    assert isinstance(c_t, torch.Tensor)

def test_convlstm_forward(mock_convlstm):
    batch_size, seq_length, channels, height, width = 2, 12, 1, 64, 64
    x = torch.rand(batch_size, seq_length, channels, height, width)
    
    output = mock_convlstm(x)
    
    assert output.shape == (batch_size, seq_length, 1, height, width)
    assert isinstance(output, torch.Tensor)
