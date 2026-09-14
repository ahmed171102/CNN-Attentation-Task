"""VGG16 baseline and VGG16 + self-attention models (extracted from the notebook)."""

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Activation, Conv2D, Dense, Dropout, Flatten, Layer
from tensorflow.keras.models import Model


class SelfAttention(Layer):
    """Simple non-local self-attention block over a conv feature map."""

    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels

    def build(self, input_shape):
        self.query = Conv2D(self.channels // 8, 1, padding="same")
        self.key = Conv2D(self.channels // 8, 1, padding="same")
        self.value = Conv2D(self.channels, 1, padding="same")
        self.gamma = self.add_weight(name="gamma", shape=[1], initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        h, w = tf.shape(x)[1], tf.shape(x)[2]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = tf.reshape(q, [batch_size, -1, self.channels // 8])
        k = tf.reshape(k, [batch_size, -1, self.channels // 8])
        v = tf.reshape(v, [batch_size, -1, self.channels])

        beta = tf.nn.softmax(tf.matmul(q, k, transpose_b=True), axis=-1)
        o = tf.reshape(tf.matmul(beta, v), [batch_size, h, w, self.channels])

        return self.gamma * o + x

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels})
        return config


def create_model(with_attention: bool = False) -> Model:
    """Build a transfer-learning VGG16 classifier for CIFAR-10 (32x32x3, 10 classes).

    If with_attention=True, a SelfAttention block is inserted after block4_pool.
    """
    base_model = VGG16(weights="imagenet", include_top=False, input_shape=(32, 32, 3))

    for layer in base_model.layers:
        layer.trainable = False

    if with_attention:
        x = base_model.get_layer("block4_pool").output  # 2x2x512
        x = SelfAttention(512)(x)
    else:
        x = base_model.output

    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(10)(x)
    outputs = Activation("softmax", dtype="float32")(x)

    name = "Attention_VGG16" if with_attention else "Baseline_VGG16"
    return Model(inputs=base_model.input, outputs=outputs, name=name)
