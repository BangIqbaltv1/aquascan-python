"""Prediksi single image + visualisasi pipeline CV."""
import os, sys
import cv2
import numpy as np
import tensorflow as tf
from src import config
from src.preprocessing import preprocess_pipeline, visualize_pipeline


def predict_image(image_path):
    model = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, config.MODEL_NAME))
    with open(os.path.join(config.MODEL_DIR, config.CLASS_NAMES_FILE)) as f:
        class_names = [l.strip() for l in f if l.strip()]

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    arr = np.expand_dims(cv2.resize(img_rgb, config.IMG_SIZE).astype(np.float32), axis=0)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)

    probs = model.predict(arr, verbose=0)[0]
    print("\n=== Hasil Prediksi ===")
    for name, p in zip(class_names, probs):
        print(f"  {name:<25s}: {p*100:6.2f}%")
    print(f"\n=> Kelas: {class_names[int(np.argmax(probs))]}")

    visualize_pipeline(img_bgr, save_path=os.path.join(config.OUTPUT_DIR, "predict_pipeline.png"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <path_gambar>")
    else:
        predict_image(sys.argv[1])