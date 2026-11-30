import os
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Agar tidak error pop-up
import matplotlib.pyplot as plt
import seaborn as sns
from src import config

def main():
    csv_path = os.path.join(config.OUTPUT_DIR, "fuzzy_results.csv")
    if not os.path.exists(csv_path):
        print("File fuzzy_results.csv belum ada!")
        return

    # 1. Baca Data
    df = pd.read_csv(csv_path)

    # 2. Tampilkan Tabel (Format Markdown untuk Laporan)
    print("\n=== CONTOH DATA CSV (10 Baris Pertama) ===")
    # Ambil beberapa kolom penting saja agar tabel tidak terlalu lebar
    kolom_tampil = ['Actual_Label', 'natural_polution', 'plastic_pollution', 'polythene_pollution', 'chemical_pollution', 'Fuzzy_Status']
    # Bulatkan probabilitas jadi 2 desimal
    df_tampil = df[kolom_tampil].copy().round(2)
    
    # Cetak ke terminal dalam format tabel Markdown
    print(df_tampil.head(10).to_markdown(index=False))
    print("\n")

    # 3. Buat Grafik Histogram: Distribusi Status Fuzzy
    plt.figure(figsize=(10, 6))
    status_counts = df['Fuzzy_Status'].value_counts()
    
    # Buat Bar Chart
    ax = sns.barplot(x=status_counts.values, y=status_counts.index, palette="viridis")
    
    # Tambahkan angka di ujung bar
    for i, v in enumerate(status_counts.values):
        ax.text(v + 0.5, i, str(v), color='black', va='center', fontweight='bold')

    plt.title('Distribusi Status Keparahan Pencemaran (Fuzzy Logic)', fontsize=14, fontweight='bold')
    plt.xlabel('Jumlah Gambar', fontsize=12)
    plt.ylabel('Status Keputusan', fontsize=12)
    plt.tight_layout()
    
    # Simpan Gambar
    out_path = os.path.join(config.OUTPUT_DIR, "fuzzy_histogram.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Grafik Histogram disimpan di: {out_path}")

if __name__ == "__main__":
    main()