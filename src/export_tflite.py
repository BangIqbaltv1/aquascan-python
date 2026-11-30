"""Konversi model .keras → .tflite untuk Flutter."""
import os
import tensorflow as tf
from src import config


def main():
    model = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, config.MODEL_NAME))
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic quantization
    tflite_model = converter.convert()
    out = os.path.join(config.MODEL_DIR, config.TFLITE_NAME)
    with open(out, "wb") as f:
        f.write(tflite_model)
    print(f"[OK] TFLite disimpan: {out} ({os.path.getsize(out)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()