
model1_config = {
    # **shared_config,  # Use shared config as base
    "input_channels": 1,          # Visible, ir069, ir107
    "hidden_channels": 64,        # Hidden units in LSTM
    "kernel_size": 3,             # Kernel size for convolution
    "output_channels": 1,         # 'vil'
    "num_epochs": 5,              # Number of epochs
    "learning_rate": 0.001        # Learning rate
}

# Assuming train_loader is defined elsewhere in your code
# train_model(
#     SimpleConvLSTM,
#     model1_config["input_channels"],
#     model1_config["hidden_channels"],
#     model1_config["kernel_size"],
#     model1_config["output_channels"],
#     model1_config["num_epochs"],
#     model1_config["learning_rate"],
#     train_loader
# )