from utils.data_loading import load_event
from data.model3_preprocess import preprocess_event

import numpy as np
import h5py

def predict_lightning(model, file_path, event_id):
    """Predict lightning probability using all four input images"""
    with h5py.File(file_path, 'r') as file:
        event = load_event(event_id, file_path, channel="all")
        images, time_grid, lightning_map = preprocess_event(event)  # get data

    results = []  # save the final result

    for frame_index in range(36):
        frame_time = frame_index * 300
        image_tensor = np.expand_dims(images[:, :, frame_index, :], axis=0)  # (1, 384, 384, 4)

        prediction_map = model.predict(image_tensor)[0, :, :, 0]

        threshold = 0.04
        predicted_coords = np.column_stack(np.where(prediction_map > threshold))  # (y, x)

        for (y_pred, x_pred) in predicted_coords:
            t_normalized_pred = prediction_map[y_pred, x_pred]
            t_pred = t_normalized_pred * 300 + (frame_time - 150)
            t_pred = abs(t_pred)

            # Check if lightning_map exists (for test ID, it won't)
            if lightning_map:
                if (x_pred, y_pred, frame_index) in lightning_map:
                    for (float_x, float_y) in lightning_map[(x_pred, y_pred, frame_index)]:
                        results.append([t_pred, float_x, float_y])
                else:
                    results.append([t_pred, float(x_pred), float(y_pred)])
            else:

                results.append([t_pred, float(x_pred), float(y_pred)])

    results_array =np.array(results,dtype="float32")

    return results_array