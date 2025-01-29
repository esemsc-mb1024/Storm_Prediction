import matplotlib.pyplot as plt

def visualize_predictions(true_frames, predicted_frames, num_frames=12, sample_index=6):
    """
    Visualize a batch from the predictions and their corresponding ground truth.

    Parameters:
    - true_frames: numpy array of ground truth frames
    - predicted_frames: numpy array of predicted frames
    - num_frames: Number of frames to visualize
    - sample_index: Index of the sample to visualize
    """
    fig, axes = plt.subplots(2, num_frames, figsize=(24, 8))

    for i in range(num_frames):
        # Ground truth frames
        ax_gt = axes[0, i]
        ax_gt.imshow(true_frames[sample_index, i, 0])  # Display the ground truth
        ax_gt.set_title(f"True Frame {i + 1}")
        ax_gt.axis('off')

        # Predicted frames
        ax_pred = axes[1, i]
        ax_pred.imshow(predicted_frames[sample_index, i, 0])  # Display the prediction
        ax_pred.set_title(f"Pred Frame {i + 1}")
        ax_pred.axis('off')

    plt.tight_layout()
    plt.show()