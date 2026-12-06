from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_classifier(input_shape=(11, 11, 40, 1), num_classes: int = 16) -> keras.Model:
    image = keras.Input(shape=input_shape, name="patch")
    x = layers.Conv3D(8, (1, 1, 7), padding="same", activation="relu")(image)
    x = layers.Conv3D(16, (3, 3, 5), padding="same", activation="relu")(x)
    x = layers.Conv3D(32, (5, 5, 7), padding="same", activation="relu")(x)
    x = layers.Reshape((input_shape[0], input_shape[1], input_shape[2] * 32))(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(num_classes, activation="softmax", kernel_initializer="he_normal")(x)
    return keras.Model(image, output, name="classifier_3d_cnn")


def build_discriminator(input_shape=(11, 11, 40, 1), num_classes: int = 16) -> keras.Model:
    image = keras.Input(shape=input_shape, name="patch")
    label = keras.Input(shape=(num_classes,), name="class_one_hot")
    x = layers.Conv3D(8, (1, 1, 7), padding="same", activation="relu")(image)
    x = layers.Conv3D(16, (3, 3, 5), padding="same", activation="relu")(x)
    x = layers.Conv3D(32, (5, 5, 7), padding="same", activation="relu")(x)
    x = layers.Reshape((input_shape[0], input_shape[1], input_shape[2] * 32))(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Concatenate()([x, label])
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(1, activation="sigmoid", kernel_initializer="he_normal")(x)
    return keras.Model([image, label], output, name="conditional_discriminator")


def build_cfmu(latent_dim: int = 100, num_classes: int = 16) -> keras.Model:
    noise = keras.Input(shape=(latent_dim,), name="noise")
    label = keras.Input(shape=(num_classes,), name="class_one_hot")
    x = layers.Concatenate()([noise, label])
    x = layers.Dense(7 * 7 * 256, use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.LeakyReLU(negative_slope=0.3)(x)
    x = layers.Reshape((7, 7, 256))(x)
    x = layers.Conv2DTranspose(128, 5, strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.LeakyReLU(negative_slope=0.3)(x)
    x = layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.LeakyReLU(negative_slope=0.3)(x)
    x = layers.Conv2DTranspose(1, 5, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    output = layers.Flatten()(x)
    return keras.Model([noise, label], output, name="cfmu")


class OriginalPatchHead(keras.Model):
    def __init__(self, support: np.ndarray, class_id: int):
        super().__init__(name=f"original_pgu_class_{class_id + 1}")
        self.patch_shape = tuple(support.shape[1:])
        flat = support.reshape(len(support), -1).astype(np.float32)
        self.support = tf.constant(flat)
        self.logit_layer = layers.Dense(len(support), name="support_logits")

    def call(self, features, training=False):
        weights = tf.nn.softmax(self.logit_layer(features, training=training), axis=-1)
        flat = tf.linalg.matmul(weights, self.support)
        return tf.reshape(flat, (-1, *self.patch_shape)), weights


class LocalPatchHead(keras.Model):
    def __init__(
        self,
        support: np.ndarray,
        neighbors: np.ndarray,
        class_id: int,
        *,
        rho: float = 0.2,
        distance_bias: bool = False,
    ):
        suffix = "v3a" if distance_bias else "v2"
        super().__init__(name=f"{suffix}_pgu_class_{class_id + 1}")
        self.patch_shape = tuple(support.shape[1:])
        flat = support.reshape(len(support), -1).astype(np.float32)
        self.support = tf.constant(flat)
        self.neighbors = tf.constant(neighbors.astype(np.int32))
        self.rho = tf.constant(rho, dtype=tf.float32)
        self.logit_layer = layers.Dense(len(support), name="support_logits")
        neighbor_values = flat[neighbors]
        distance = np.linalg.norm(neighbor_values.astype(np.float64) - flat[:, None].astype(np.float64), axis=2)
        mean = distance.mean(axis=1, keepdims=True)
        std = distance.std(axis=1, keepdims=True)
        q = (distance - mean) / np.maximum(std, 1e-8)
        self.normalized_distance = tf.constant(q.astype(np.float32))
        self.distance_bias = distance_bias
        if distance_bias:
            self.beta = self.add_weight(name="beta", shape=(), initializer="zeros", trainable=True)

    def call(self, features, anchor_indices, training=False):
        anchor_indices = tf.cast(anchor_indices, tf.int32)
        all_logits = self.logit_layer(features, training=training)
        neighbor_ids = tf.gather(self.neighbors, anchor_indices)
        logits = tf.gather(all_logits, neighbor_ids, batch_dims=1)
        if self.distance_bias:
            q = tf.gather(self.normalized_distance, anchor_indices)
            logits = logits - self.beta * q
        weights = tf.nn.softmax(logits, axis=-1)
        anchors = tf.gather(self.support, anchor_indices)
        neighbor_values = tf.gather(self.support, neighbor_ids)
        local_mix = tf.reduce_sum(weights[..., None] * neighbor_values, axis=1)
        flat = (1.0 - self.rho) * anchors + self.rho * local_mix
        return tf.reshape(flat, (-1, *self.patch_shape)), weights

