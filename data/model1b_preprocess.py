from utils.data_loading import load_event
from data.preprocess import resize_data, normalize_data

import numpy as np

def prepare_data_1b(event_ids_chunk, input_frames=12, output_frames=12, stride=2):
    X, Y = [], []

    for event_id in event_ids_chunk:
        vis, ir069, ir107, vil = load_event(event_id, file_path="data/repaired/train.h5", channel="task1b")  # (384, 384, 36, 4)
        vis = normalize_data(resize_data(vis))
        ir069 = normalize_data(ir069)
        ir107 = normalize_data(ir107)
        vil = normalize_data(resize_data(vil))
        event_data = np.stack([vis, ir069, ir107, vil], axis=-1)

        for i in range(0, event_data.shape[-2] - (input_frames + output_frames) + 1, stride):
            X.append(event_data[..., i:i+input_frames, :])  # 输入：所有通道
            Y.append(event_data[..., i+input_frames:i+input_frames+output_frames, 3])  # 仅 vil 作为输出

    X, Y = np.array(X), np.array(Y)
    # X = np.expand_dims(np.transpose(X, (0, 1, 2, 3)), axis=-1)  # (batch_size, height, width, time_steps, channels)
    Y = np.expand_dims(np.transpose(Y, (0, 1, 2, 3)), axis=-1)  # (batch_size, height, width, time_steps, 1)
    return X, Y