import os
import numpy as np
import pandas as pd
import tensorflow as tf
from src import config
from src.dataset_loader import load_all_splits

def main():
    print("=== Ekstraksi Prediksi CNN ke CSV ===")
    model = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, "aquascan_mobilenetv2.keras"))
    _, _, test_ds, class_names = load_all_splits()
    
    # Ambil data gambar dan label
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    preds = model.predict(test_ds, verbose=0)
    
    # Buat DataFrame
    df = pd.DataFrame(preds, columns=class_names)
    df['Actual_Label'] = [class_names[i] for i in y_true]
    
    # Simpan ke CSV
    csv_path = os.path.join(config.OUTPUT_DIR, "cnn_predictions.csv")
    df.to_csv(csv_path, index=False)
    print(f"[OK] Berhasil menyimpan prediksi ke: {csv_path}")

if __name__ == "__main__":
    main()