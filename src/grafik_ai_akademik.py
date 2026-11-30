import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from src import config

def plot_fuzzy_membership():
    """1. Membuat Grafik Fungsi Keanggotaan Fuzzy (Fuzzifikasi)"""
    x = np.linspace(0, 1, 500)
    
    # Fungsi yang sama dengan yang ada di fuzzy_logic.py
    def hitung_tinggi(val):
        return np.clip((val - 0.3) / 0.4, 0, 1)
    
    def hitung_rendah(val):
        return np.clip((0.6 - val) / 0.4, 0, 1)

    y_tinggi = hitung_tinggi(x)
    y_rendah = hitung_rendah(x)

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_tinggi, label='TINGGI', color='red', linewidth=2)
    plt.plot(x, y_rendah, label='RENDAH', color='blue', linewidth=2)
    
    plt.title('Fungsi Keanggotaan Fuzzy (Fuzzifikasi)', fontweight='bold')
    plt.xlabel('Nilai Probabilitas CNN (0.0 - 1.0)')
    plt.ylabel('Derajat Keanggotaan (0.0 - 1.0)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "fuzzy_membership.png"), dpi=150)
    plt.close()
    print("[OK] Grafik Fungsi Keanggotaan Fuzzy disimpan.")

def plot_roc_curve():
    """2. Membuat Grafik ROC Curve Multi-class dari data CNN"""
    csv_path = os.path.join(config.OUTPUT_DIR, "cnn_predictions.csv")
    if not os.path.exists(csv_path):
        print("File cnn_predictions.csv belum ada!")
        return

    df = pd.read_csv(csv_path)
    class_names = ['Algae_Pollution', 'chemical_pollution', 'mixed_pollution', 
                   'natural_polution', 'plastic_pollution', 'polythene_pollution']
    
    # Binarize label (One-vs-Rest)
    y_true = label_binarize(df['Actual_Label'], classes=class_names)
    y_score = df[class_names].values
    n_classes = len(class_names)

    # Hitung ROC untuk setiap kelas
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label='ROC curve of class {0} (AUC = {1:0.2f})'
                 ''.format(class_names[i], roc_auc[i]))

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) Multi-class', fontweight='bold')
    plt.legend(loc="lower right", fontsize='small')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "roc_curve.png"), dpi=150)
    plt.close()
    print("[OK] Grafik ROC Curve disimpan.")

def main():
    print("=== Membuat Grafik Standar Akademik AI ===")
    plot_fuzzy_membership()
    plot_roc_curve()
    print("\nSilakan cek folder outputs/ untuk melihat hasilnya!")

if __name__ == "__main__":
    main()