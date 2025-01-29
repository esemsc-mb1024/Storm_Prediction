from models.model1a import SimpleConvLSTM

import torch.nn as nn
import torch.optim as optim

def train_model(model_class, input_channels, hidden_channels, kernel_size, output_channels, num_epochs, learning_rate, train_loader):
    """
    Trains a given model using the provided training data.

    Args:
        model_class (torch.nn.Module): The class of the model to be trained.
        input_channels (int): Number of input channels for the model.
        hidden_channels (int): Number of hidden channels for the model.
        kernel_size (int): Size of the convolutional kernel.
        output_channels (int): Number of output channels for the model.
        num_epochs (int): Number of epochs to train the model.
        learning_rate (float): Learning rate for the optimizer.
        train_loader (torch.utils.data.DataLoader): DataLoader for the training data.

    Returns:
        None
    """
    # Create the model
    model = model_class(input_channels, hidden_channels, kernel_size, output_channels)
    criterion = nn.MSELoss()           # Loss function
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # Optimizer

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, targets in train_loader:
            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)  # Note: inputs should be of shape [batch_size, seq_length, channels, height, width]

            # Compute loss
            loss = criterion(outputs, targets)  # targets should have the same shape as outputs

            # Backward pass
            loss.backward()

            # Update parameters
            optimizer.step()

            running_loss += loss.item()

        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}')

# Assuming train_loader is defined elsewhere in your code
# train_model(SimpleConvLSTM, input_channels, hidden_channels, kernel_size, output_channels, num_epochs, learning_rate, train_loader)