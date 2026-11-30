import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from src import config

def main():
    csv_path = os.path.join(config.OUTPUT_DIR, "fuzzy_results.csv")
    if not os.path.exists(csv_path):
        print("File fuzzy_results.csv belum ada!")
        return

    df = pd.read_csv(csv_path)

    # ==========================================
    # 1. DISTRIBUSI KELAS DATASET ASLI (Class Imbalance)
    # ==========================================
    plt.figure(figsize=(10, 5))
    sns.countplot(y='Actual_Label', data=df, palette='Set2', order=df['Actual_Label'].value_counts().index)
    plt.title('Distribusi Kelas pada Data Test (Class Imbalance)', fontweight='bold')
    plt.xlabel('Jumlah Gambar')
    plt.ylabel('Kelas Asli')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "distribusi_kelas.png"), dpi=150)
    plt.close()

    # ==========================================
    # 2. EVALUASI KESESUAIAN FUZZY DENGAN LABEL ASLI
    # ==========================================
    # Membuat aturan pencocokan sederhana
    def cek_kesesuaian(row):
        status = row['Fuzzy_Status']
        label = row['Actual_Label']
        
        # Jika status Bahaya Plastik, apakah label aslinya Plastik/Polythene?
        if 'Plastik' in status and label in ['plastic_pollution', 'polythene_pollution']:
            return 'Sesuai'
        # Jika status Bahaya Kimia, apakah label aslinya Chemical?
        elif 'Kimia' in status and label == 'chemical_pollution':
            return 'Sesuai'
        # Jika status Relatif Aman, apakah label aslinya Natural/Algae?
        elif 'Relatif Aman' in status and label in ['natural_polution', 'Algae_Pollution']:
            return 'Sesuai'
        else:
            return 'Tidak Sesuai'

    df['Kesesuaian'] = df.apply(cek_kesesuaian, axis=1)
    
    plt.figure(figsize=(6, 6))
    kesesuaian_counts = df['Kesesuaian'].value_counts()
    plt.pie(kesesuaian_counts, labels=kesesuaian_counts.index, autopct='%1.1f%%', 
            colors=['#66b3ff','#ff9999'], startangle=90, explode=(0.1, 0))
    plt.title('Tingkat Kesesuaian Keputusan Fuzzy Logic\ndengan Label Asli (Ground Truth)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "kesesuaian_fuzzy.png"), dpi=150)
    plt.close()

    print("[OK] Grafik Distribusi Kelas dan Kesesuaian Fuzzy berhasil dibuat di folder outputs/!")

if __name__ == "__main__":
    main()