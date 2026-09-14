"""CIFAR-10 data loading + augmentation pipeline (extracted from the notebook)."""

import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

BATCH_SIZE = 128

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])


def load_cifar10():
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    return (X_train, y_train), (X_test, y_test)


def create_dataset(X, y, batch_size=BATCH_SIZE, is_training=True):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if is_training:
        ds = ds.shuffle(5000)
        ds = ds.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    ds = ds.batch(batch_size)
    ds = ds.cache()
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def get_datasets(batch_size=BATCH_SIZE):
    (X_train, y_train), (X_test, y_test) = load_cifar10()
    train_ds = create_dataset(X_train, y_train, batch_size, is_training=True)
    test_ds = create_dataset(X_test, y_test, batch_size, is_training=False)
    return train_ds, test_ds
