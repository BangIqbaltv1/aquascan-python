import os
import pandas as pd
import numpy as np
from src import config

# Fungsi Keanggotaan (Fuzzifikasi)
def hitung_tinggi(x):
    return np.clip((x - 0.3) / 0.4, 0, 1) # Mulai tinggi jika > 30%

def hitung_rendah(x):
    return np.clip((0.6 - x) / 0.4, 0, 1) # Mulai rendah jika < 60%

def evaluate_fuzzy(row):
    # Gabungkan probabilitas kelas
    plastik = row['plastic_pollution'] + row['polythene_pollution']
    kimia = row['chemical_pollution']
    organik = row['natural_polution'] + row['Algae_Pollution']
    
    # Fuzzifikasi
    plastik_tinggi = hitung_tinggi(plastik)
    organik_rendah = hitung_rendah(organik)
    kimia_tinggi = hitung_tinggi(kimia)
    organik_tinggi = hitung_tinggi(organik)
    
    # Rule Base (Inferensi)
    # 1. Jika Plastik Tinggi dan Organik Rendah -> Bahaya Plastik
    rule1 = min(plastik_tinggi, organik_rendah)
    
    # 2. Jika Kimia Tinggi -> Bahaya Kimia
    rule2 = kimia_tinggi
    
    # 3. Jika Organik Tinggi dan Plastik Rendah -> Relatif Aman
    plastik_rendah = hitung_rendah(plastik)
    rule3 = min(organik_tinggi, plastik_rendah)
    
    # Defuzzifikasi (Ambil rule terkuat)
    max_rule = max(rule1, rule2, rule3)
    
    if max_rule == rule1 and rule1 > 0:
        return "BAHAYA: Dominan Sampah Plastik", max_rule
    elif max_rule == rule2 and rule2 > 0:
        return "BAHAYA: Limbah Kimia", max_rule
    elif max_rule == rule3 and rule3 > 0:
        return "RELATIF AMAN: Dominan Organik/Alami", max_rule
    else:
        return "WASPADA: Kondisi Campuran", max_rule

def main():
    csv_path = os.path.join(config.OUTPUT_DIR, "cnn_predictions.csv")
    if not os.path.exists(csv_path):
        print("File CSV belum ada. Jalankan `python -m src.extract_to_csv` dulu.")
        return

    df = pd.read_csv(csv_path)
    print("=== Hasil Evaluasi Fuzzy Logic ===")
    
    results = []
    for index, row in df.iterrows():
        status, derajat = evaluate_fuzzy(row)
        results.append(status)
    
    df['Fuzzy_Status'] = results
    df.to_csv(os.path.join(config.OUTPUT_DIR, "fuzzy_results.csv"), index=False)
    
    # Tampilkan beberapa contoh
    print(df[['Actual_Label', 'Fuzzy_Status']].head(10).to_string())
    print(f"\n[OK] Hasil lengkap disimpan ke: outputs/fuzzy_results.csv")

if __name__ == "__main__":
    main()