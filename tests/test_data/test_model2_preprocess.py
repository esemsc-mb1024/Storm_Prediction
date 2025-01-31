import pytest
import numpy as np
from unittest.mock import patch
import cv2
from data.model2_preprocess import min_max_normalize, upsample
 
def test_min_max_normalize():
    """
    Test the `min_max_normalize` function to ensure correct normalization.
    """
    img = np.array([[0, 50, 100], [150, 200, 255]], dtype=np.float32)
    normalized_img = min_max_normalize(img)
 
    assert normalized_img.min() == 0.0, "Minimum value after normalization should be 0."
    assert normalized_img.max() == 1.0, "Maximum value after normalization should be 1."
    assert normalized_img.shape == img.shape, "Shape of the output should be same as input."
 
 
def test_min_max_normalize_negative_values():
    """
    Test min_max_normalize with an image that contains negative values.
    """
    img = np.array([[-100, 0, 50], [100, 150, 200]], dtype=np.float32)
    normalized_img = min_max_normalize(img)
 
    assert normalized_img.min() == 0.0, "Minimum value should be 0."
    assert normalized_img.max() == 1.0, "Maximum value should be 1."
 
 
def test_min_max_normalize_large_range():
    """
    Test min_max_normalize with a large range of values.
    """
    img = np.array([[1, 1000], [5000, 10000]], dtype=np.float32)
    normalized_img = min_max_normalize(img)
 
    assert normalized_img.min() == 0.0, "Minimum value should be 0."
    assert normalized_img.max() == 1.0, "Maximum value should be 1."
 
 
 
def test_upsample_already_large():
    """
    Test upsample with an image that is already 384x384.
    """
    img = np.random.rand(384, 384)
    upsampled_img = upsample(img)
 
    assert upsampled_img.shape == (384, 384), "Upsampled image should remain (384, 384)."
    assert np.allclose(img, upsampled_img), "If the image is already 384x384, it should remain unchanged."
 
 
def test_upsample_different_aspect_ratio():
    """
    Test upsample with a non-square image.
    """
    img = np.random.rand(192, 256)  # Non-square image
    upsampled_img = upsample(img)
 
    assert upsampled_img.shape == (384, 384), "Upsampled image should be forced to (384, 384), losing aspect ratio."
 
 
def test_upsample_edge_case_empty_image():
    """
    Test upsample with an empty image.
    """
    img = np.array([]).reshape(0, 0)
    with pytest.raises(cv2.error):
        upsample(img)