import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from src import config
from src.dataset_loader import load_split

def main():
    print("=== Evaluasi Ensemble (MobileNetV2 + InceptionV3) ===")
    
    # 1. Load kedua model
    model_mobilenet = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, "aquascan_mobilenetv2.keras"))
    model_inception = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, "aquascan_inceptionv3.keras"))

    # 2. Load data test (kita butuh dua versi: 224x224 dan 299x299)
    test_dir = os.path.join(config.DATA_DIR, "test")
    
    # Data untuk MobileNet (224x224)
    config.IMG_SIZE = (224, 224)
    test_ds_mobile, class_names = load_split(test_dir, shuffle=False)
    
    # Data untuk Inception (299x299)
    config.IMG_SIZE = (299, 299)
    test_ds_inception, _ = load_split(test_dir, shuffle=False)

    # 3. Ambil Ground Truth
    y_true = np.concatenate([y.numpy() for _, y in test_ds_mobile], axis=0)

    # 4. Prediksi dengan MobileNet
    print("Memprediksi dengan MobileNetV2...")
    preds_mobile = model_mobilenet.predict(test_ds_mobile, verbose=0)
    
    # 5. Prediksi dengan Inception
    print("Memprediksi dengan InceptionV3...")
    preds_inception = model_inception.predict(test_ds_inception, verbose=0)

    # 6. ENSEMBLE: Rata-rata probabilitas
    print("Menggabungkan hasil (Ensemble)...")
    preds_ensemble = (preds_mobile + preds_inception) / 2.0
    y_pred_ensemble = np.argmax(preds_ensemble, axis=1)

    # 7. Evaluasi
    acc = accuracy_score(y_true, y_pred_ensemble)
    print(f"\nTest Accuracy Ensemble: {acc*100:.2f}%\n")
    print(classification_report(y_true, y_pred_ensemble, target_names=class_names, digits=4))

    # 8. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_ensemble)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix — Ensemble (MobileNetV2 + InceptionV3)")
    out = os.path.join(config.OUTPUT_DIR, "confusion_matrix_ensemble.png")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f"[OK] Confusion matrix disimpan di: {out}")

if __name__ == "__main__":
    main()