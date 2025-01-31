def build_model():
    model = Sequential([
        ConvLSTM2D(filters=64, kernel_size=(3, 3), padding="same", return_sequences=True, input_shape=(192, 192, 12, 4)),
        BatchNormalization(),
        Dropout(0.1),

        ConvLSTM2D(filters=64, kernel_size=(3, 3), padding="same", return_sequences=True),
        BatchNormalization(),
        Dropout(0.1),

        ConvLSTM2D(filters=64, kernel_size=(3, 3), padding="same", return_sequences=True),
        BatchNormalization(),
        Dropout(0.1),

        Conv3D(filters=1, kernel_size=(3, 3, 3), activation="sigmoid", padding="same")  # 使用 tanh 替代 sigmoid
    ])

    def ssim_loss(y_true, y_pred):
      return 1 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

    model.compile(optimizer="adam", loss=ssim_loss)

    # model.compile(optimizer="adam", loss="mse")
    return model