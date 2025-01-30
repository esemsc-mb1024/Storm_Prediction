import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_unet_model(input_shape=(384, 384, 4)):
    """
    Builds a U-Net model for image segmentation.

    Parameters:
    input_shape (tuple): Shape of the input tensor, default is (384, 384, 4).

    Returns:
    keras.Model: Compiled U-Net model.
    """
    inputs = keras.Input(shape=input_shape)

    # Encoder Contracting Path
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # bottom
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c4)

    # Decoder (Expanding Path)
    u1 = layers.UpSampling2D((2, 2))(c4)
    u1 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u1)
    m1 = layers.Concatenate()([u1, c3])

    u2 = layers.UpSampling2D((2, 2))(m1)
    u2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u2)
    m2 = layers.Concatenate()([u2, c2])

    u3 = layers.UpSampling2D((2, 2))(m2)
    u3 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u3)
    m3 = layers.Concatenate()([u3, c1])

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid", padding='same')(m3)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model