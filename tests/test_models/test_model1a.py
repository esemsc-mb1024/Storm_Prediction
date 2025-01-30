import pytest
import tensorflow as tf
import numpy as np
from models.model1a import build_model

@pytest.fixture
def model():
    """Fixture to create the model before each test."""
    return build_model()

def test_model_structure(model):
    """Test if the model is built correctly."""
    assert isinstance(model, tf.keras.models.Sequential), "Model should be a Sequential model"
    assert model.input_shape == (None, 192, 192, 12, 1), "Incorrect input shape"

    expected_layer_types = [
        tf.keras.layers.ConvLSTM2D,
        tf.keras.layers.BatchNormalization,
        tf.keras.layers.Dropout,
        tf.keras.layers.ConvLSTM2D,
        tf.keras.layers.BatchNormalization,
        tf.keras.layers.Dropout,
        tf.keras.layers.ConvLSTM2D,
        tf.keras.layers.BatchNormalization,
        tf.keras.layers.Dropout,
        tf.keras.layers.Conv3D
    ]

    actual_layer_types = [type(layer) for layer in model.layers]

    for expected, actual in zip(expected_layer_types, actual_layer_types):
        assert issubclass(actual, expected), f"Expected {expected}, got {actual}"

def test_model_compilation(model):
    """Test if the model is compiled with the correct loss function and optimizer."""
    assert model.optimizer.__class__.__name__ == "Adam", "Optimizer should be Adam"

    # Check if the loss function is the custom SSIM loss
    assert model.loss.__name__ == "ssim_loss", "Loss function should be SSIM loss"

def test_model_forward_pass(model):
    """Test a forward pass through the model with random input."""
    batch_size = 2  # Small batch for testing
    dummy_input = np.random.rand(batch_size, 192, 192, 12, 1).astype(np.float32)
    
    output = model(dummy_input)
    
    assert output.shape == (batch_size, 192, 192, 12, 1), f"Unexpected output shape: {output.shape}"
