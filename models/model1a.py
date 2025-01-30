import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, BatchNormalization, Conv3D, Dropout

def build_model():
    model = Sequential([
        ConvLSTM2D(filters=64, kernel_size=(3, 3), padding="same", return_sequences=True, input_shape=(192, 192,12, 1)),
        BatchNormalization(),
        Dropout(0.1),

        ConvLSTM2D(filters=64, kernel_size=(3, 3), padding="same", return_sequences=True),
        BatchNormalization(),
        Dropout(0.1),

        ConvLSTM2D(filters=64, kernel_size=(3, 3), padding="same", return_sequences=True),
        BatchNormalization(),
        Dropout(0.1),

        Conv3D(filters=1, kernel_size=(3, 3, 3), activation="sigmoid", padding="same")
    ])

    def ssim_loss(y_true, y_pred):
      return 1 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

    model.compile(optimizer="adam", loss=ssim_loss)

    return model