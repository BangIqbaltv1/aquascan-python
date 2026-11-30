"""Loader dataset dari folder train/val/test."""
import os
import tensorflow as tf
from src import config


def load_split(split_dir, shuffle=True):
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir, image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE, shuffle=shuffle, seed=config.SEED)
    return ds.prefetch(tf.data.AUTOTUNE), ds.class_names


def load_all_splits():
    train_ds, class_names = load_split(os.path.join(config.DATA_DIR, "train"), shuffle=True)
    val_ds, _             = load_split(os.path.join(config.DATA_DIR, "val"),   shuffle=False)
    test_ds, _            = load_split(os.path.join(config.DATA_DIR, "test"),  shuffle=False)
    return train_ds, val_ds, test_ds, class_names