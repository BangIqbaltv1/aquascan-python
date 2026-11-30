"""Arsitektur MobileNetV2 untuk klasifikasi sampah permukaan air."""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from src import config


def build_model(num_classes, img_size=config.IMG_SIZE, fine_tune=False):
    base_model = MobileNetV2(input_shape=(*img_size, 3),
                            include_top=False, weights="imagenet")
    base_model.trainable = fine_tune
    if fine_tune:
        for layer in base_model.layers[:config.FINE_TUNE_AT]:
            layer.trainable = False

    inputs = tf.keras.Input(shape=(*img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="AquaScan_MobileNetV2"), base_model


def compile_stage1(model):
    model.compile(optimizer=tf.keras.optimizers.Adam(config.STAGE1_LR),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def compile_stage2(model):
    model.compile(optimizer=tf.keras.optimizers.Adam(config.STAGE2_LR),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])