import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from src import config

def count_images(split_name):
    """Menghitung jumlah gambar per kelas di setiap folder split."""
    split_dir = os.path.join(config.DATA_DIR, split_name)
    counts = {}
    if not os.path.exists(split_dir):
        return counts
        
    for cls in os.listdir(split_dir):
        cls_dir = os.path.join(split_dir, cls)
        if os.path.isdir(cls_dir):
            # Hitung file gambar saja
            valid_exts = ('.jpg', '.jpeg', '.png')
            count = len([f for f in os.listdir(cls_dir) if f.lower().endswith(valid_exts)])
            counts[cls] = count
    return counts

def main():
    print("=== Exploratory Data Analysis (EDA) Dataset ===")
    
    # 1. Kumpulkan Data
    train_counts = count_images("train")
    val_counts = count_images("val")
    test_counts = count_images("test")
    
    classes = list(train_counts.keys())
    
    # 2. Buat DataFrame
    data = []
    for cls in classes:
        tr = train_counts.get(cls, 0)
        va = val_counts.get(cls, 0)
        te = test_counts.get(cls, 0)
        total = tr + va + te
        data.append({
            'Kelas': cls,
            'Train': tr,
            'Val': va,
            'Test': te,
            'Total': total
        })
        
    df = pd.DataFrame(data)
    
    # Hitung total keseluruhan untuk persentase
    total_all = df['Total'].sum()
    df['Persentase (%)'] = (df['Total'] / total_all * 100).round(2)
    
    # 3. Tampilkan Tabel Markdown (Untuk Laporan)
    print("\n--- TABEL DISTRIBUSI DATASET ---")
    print(df.to_markdown(index=False))
    print(f"\nTotal Keseluruhan Gambar: {total_all}")

    # 4. Buat Grafik Histogram (Grouped Bar Chart)
    # Ubah format DataFrame agar cocok untuk Seaborn (melt)
    df_melted = df.melt(id_vars='Kelas', value_vars=['Train', 'Val', 'Test'], 
                        var_name='Split', value_name='Jumlah')
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_melted, x='Kelas', y='Jumlah', hue='Split', palette='viridis')
    
    plt.title('Distribusi Jumlah Gambar per Kelas (Train, Val, Test)', fontweight='bold', fontsize=14)
    plt.xlabel('Kelas Pencemaran', fontweight='bold')
    plt.ylabel('Jumlah Gambar', fontweight='bold')
    plt.xticks(rotation=15)
    plt.legend(title='Dataset Split')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    out_path = os.path.join(config.OUTPUT_DIR, "eda_distribusi_dataset.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    
    print(f"\n[OK] Grafik EDA disimpan di: {out_path}")

if __name__ == "__main__":
    main()