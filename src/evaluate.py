"""Evaluasi: confusion matrix + classification report."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # <-- Tambahkan ini
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from src import config
from src.dataset_loader import load_all_splits


def main():
    model = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, config.MODEL_NAME))
    _, _, test_ds, class_names = load_all_splits()

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)

    print(f"\nTest Accuracy: {accuracy_score(y_true, y_pred)*100:.2f}%\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix — AquaScan")
    out = os.path.join(config.OUTPUT_DIR, "confusion_matrix.png")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


if __name__ == "__main__":
    main()