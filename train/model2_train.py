import os
import time
import torch
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from eval.model2_eval import plot_losses


def train(model, train_loader, val_loader, epochs=10, device='cuda'):
    """
    Train a given model using the provided training and validation data loaders.

    Args:
        model (torch.nn.Module): The model to be trained.
        train_loader (torch.utils.data.DataLoader): DataLoader for the training data.
        val_loader (torch.utils.data.DataLoader): DataLoader for the validation data.
        epochs (int, optional): Number of epochs to train the model. Default is 10.
        device (str, optional): Device to use for training ('cuda' or 'cpu'). Default is 'cuda'.

    Returns:
        None
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = torch.nn.L1Loss()

    train_losses = []  # Store training losses
    val_losses = []  # Store validation losses

    save_dir = "./models"
    os.makedirs(save_dir, exist_ok=True)

    best_val_loss = float("inf")  # Track the best validation loss

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()  # Start epoch timer

        # Initialize progress bar for training
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (inputs, targets) in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # Update progress bar with current loss and ETA
            avg_loss = train_loss / (batch_idx + 1)
            elapsed_time = time.time() - start_time
            eta = elapsed_time / (batch_idx + 1) * (len(train_loader) - (batch_idx + 1))
            pbar.set_postfix({"Loss": f"{avg_loss:.4f}", "ETA": f"{eta:.2f}s"})

        # End epoch timer
        epoch_time = time.time() - start_time

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        # Compute average losses
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        # Store losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Plot live loss
        plot_losses(train_losses, val_losses)

        # Save the model if validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved at epoch {epoch+1} with validation loss: {best_val_loss:.4f}")

        # Save a checkpoint after every epoch (optional)
        checkpoint_path = os.path.join(save_dir, f"epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Checkpoint saved for epoch {epoch+1}.")

        # Print epoch results
        print(
            f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Time: {epoch_time:.2f} seconds"
        )
