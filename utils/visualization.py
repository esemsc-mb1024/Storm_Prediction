import matplotlib.pyplot as plt

def visualize_predictions(sample_X, pred_Y, sample_Y):
    """
    Visualize the input, predicted, and true values.

    Parameters:
    sample_X (numpy.ndarray): The input samples.
    pred_Y (numpy.ndarray): The predicted values.
    sample_Y (numpy.ndarray): The true values.
    """
    fig, axes = plt.subplots(3, 12, figsize=(20, 5))

    for i in range(12):
        axes[0, i].imshow(sample_X[:, :, i, 0], cmap='jet')
        axes[0, i].axis('off')
        axes[0, i].set_title(f"Input {i+1}")

        axes[1, i].imshow(pred_Y[:, :, i, 0], cmap='jet')
        axes[1, i].axis('off')
        axes[1, i].set_title(f"Pred {i+1}")

        axes[2, i].imshow(sample_Y[:, :, i, 0], cmap='jet')
        axes[2, i].axis('off')
        axes[2, i].set_title(f"True {i+1}")

    plt.tight_layout()
    plt.show()