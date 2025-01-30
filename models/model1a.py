import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
<<<<<<< HEAD
=======
import cv2
>>>>>>> refs/remotes/origin/main
import time
from tqdm import tqdm


class SimpleConvLSTMCell(nn.Module):
    """
    A Convolutional Long Short-Term Memory (ConvLSTM) cell.

    Args:
        input_channels (int): Number of channels in the input tensor.
        hidden_channels (int): Number of channels in the hidden state.
        kernel_size (int): Size of the convolutional kernel.
        bias (bool, optional): If True, adds a learnable bias to the output. Default is True.

    Attributes:
        input_channels (int): Number of channels in the input tensor.
        hidden_channels (int): Number of channels in the hidden state.
        kernel_size (int): Size of the convolutional kernel.
        bias (bool): If True, adds a learnable bias to the output.
        padding (int): Padding size for the convolutional layers.
        Wxi (nn.Conv2d): Convolutional layer for input gate.
        Wxf (nn.Conv2d): Convolutional layer for forget gate.
        Wxc (nn.Conv2d): Convolutional layer for cell state.
        Whi (nn.Conv2d): Convolutional layer for hidden state input gate.
        Whf (nn.Conv2d): Convolutional layer for hidden state forget gate.

    Methods:
        forward(x, hidden):
            Forward pass for the ConvLSTM cell.

            Args:
                x (torch.Tensor): Input tensor.
                hidden (tuple): Tuple containing the previous hidden state (h_prev) and cell state (c_prev).

            Returns:
                tuple: Tuple containing the current hidden state (h_t) and cell state (c_t).
    """
    def __init__(self, input_channels, hidden_channels, kernel_size, bias=True):
        super(SimpleConvLSTMCell, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.bias = bias

        # Calculate padding for kernel
        self.padding = kernel_size // 2

        # Convolutional layers for input and hidden states
        self.Wxi = nn.Conv2d(input_channels, hidden_channels, kernel_size, padding=self.padding, bias=self.bias)
        self.Wxf = nn.Conv2d(input_channels, hidden_channels, kernel_size, padding=self.padding, bias=self.bias)
        self.Wxc = nn.Conv2d(input_channels, hidden_channels, kernel_size, padding=self.padding, bias=self.bias)

        self.Whi = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=self.padding, bias=self.bias)
        self.Whf = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=self.padding, bias=self.bias)

    def forward(self, x, hidden):
        h_prev, c_prev = hidden

        # Input gate
        i_t = torch.sigmoid(self.Wxi(x) + self.Whi(h_prev))
        # Forget gate
        f_t = torch.sigmoid(self.Wxf(x) + self.Whf(h_prev))
        # Cell state
        c_t = f_t * c_prev + i_t * torch.tanh(self.Wxc(x))

        # Hidden state
        h_t = torch.sigmoid(c_t)  # Direct output from cell state

        return h_t, c_t

class SimpleConvLSTM(nn.Module):
    """
    A simple Convolutional LSTM (ConvLSTM) model.

    Args:
        input_channels (int): Number of input channels.
        hidden_channels (int): Number of hidden channels in the ConvLSTM cell.
        kernel_size (int or tuple): Size of the convolutional kernel.
        output_channels (int): Number of output channels.

    Methods:
        forward(x):
            Forward pass through the ConvLSTM model.

            Args:
                x (torch.Tensor): Input tensor of shape 
                                  (batch_size, seq_length, channels, height, width).

            Returns:
                torch.Tensor: Output tensor of shape 
                              (batch_size, seq_length, output_channels, height, width).
    """
    def __init__(self, input_channels, hidden_channels, kernel_size, output_channels):
        super(SimpleConvLSTM, self).__init__()
        self.cell = SimpleConvLSTMCell(input_channels, hidden_channels, kernel_size)
        self.output_conv = nn.Conv2d(hidden_channels, output_channels, kernel_size=3, padding=1)

    def forward(self, x):
        batch_size, seq_length, channels, height, width = x.size()
        h_t, c_t = (torch.zeros(batch_size, self.cell.hidden_channels, height, width).to(x.device),
                    torch.zeros(batch_size, self.cell.hidden_channels, height, width).to(x.device))

        outputs = []
        for t in range(seq_length):
            h_t, c_t = self.cell(x[:, t, :, :, :], (h_t, c_t))
            outputs.append(h_t)

        # Stack the outputs over time
        outputs = torch.stack(outputs, dim=1)  # Shape: [batch_size, seq_length, hidden_channels, height, width]

        # Apply the final convolution layer
        outputs = self.output_conv(outputs.view(-1, self.cell.hidden_channels, height, width))

        outputs = torch.sigmoid(outputs)

        return outputs.view(batch_size, seq_length, -1, height, width)
    
    