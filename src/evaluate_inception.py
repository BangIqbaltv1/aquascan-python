import os
import numpy as np
import matplotlib
matplotlib.use('Agg') # Agar tidak error tkinter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from src import config
from src.dataset_loader import load_all_splits

def main():
    print("=== Evaluasi Model InceptionV3 ===")
    model_path = os.path.join(config.MODEL_DIR, "aquascan_inceptionv3.keras")
    model = tf.keras.models.load_model(model_path)

    # --- PERBAIKAN DI SINI ---
    # Simpan ukuran asli (224), ubah sementara ke 299 untuk InceptionV3
    original_size = config.IMG_SIZE
    config.IMG_SIZE = (299, 299)
    
    # Load data test dengan ukuran 299x299
    _, _, test_ds, class_names = load_all_splits()
    
    # Kembalikan ukuran ke setelan awal (224) agar tidak mengganggu script lain
    config.IMG_SIZE = original_size 
    # -------------------------

    # Evaluasi
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    print(f"\nTest Accuracy InceptionV3: {acc*100:.2f}%\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", # Warna beda dengan MobileNet
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix — InceptionV3")
    out = os.path.join(config.OUTPUT_DIR, "confusion_matrix_inception.png")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f"[OK] Confusion matrix disimpan di: {out}")

if __name__ == "__main__":
    main()