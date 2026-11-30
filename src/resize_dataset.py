import os
import cv2
from src import config
from tqdm import tqdm # Untuk progress bar (pip install tqdm)

def crop_center_square(img):
    """Memotong gambar menjadi persegi 1:1 dari bagian tengah."""
    h, w = img.shape[:2]
    min_dim = min(h, w)
    top = (h - min_dim) // 2
    left = (w - min_dim) // 2
    return img[top:top+min_dim, left:left+min_dim]

def process_split(split_name, target_size=(224, 224)):
    src_dir = os.path.join(config.DATA_DIR, split_name)
    dst_dir = os.path.join(config.DATA_DIR + "_processed", split_name)

    if not os.path.exists(src_dir):
        print(f"[WARN] Folder {src_dir} tidak ditemukan. Skip.")
        return

    classes = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))]
    
    print(f"\nMemproses split: {split_name.upper()}...")
    for cls in classes:
        cls_src = os.path.join(src_dir, cls)
        cls_dst = os.path.join(dst_dir, cls)
        os.makedirs(cls_dst, exist_ok=True)

        images = [f for f in os.listdir(cls_src) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_name in tqdm(images, desc=f"  [{cls}]"):
            img_path = os.path.join(cls_src, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
            
            # 1. Crop jadi persegi (1:1)
            img_square = crop_center_square(img)
            
            # 2. Resize ke target_size (misal 224x224)
            img_resized = cv2.resize(img_square, target_size, interpolation=cv2.INTER_AREA)
            
            # 3. Simpan
            dst_path = os.path.join(cls_dst, img_name)
            cv2.imwrite(dst_path, img_resized)

    print(f"[OK] Selesai memproses {split_name}.")

if __name__ == "__main__":
    print(f"Memproses dataset ke ukuran 224x224 (1:1 Ratio)...")
    
    # Proses ketiga folder
    process_split("train")
    process_split("val")
    process_split("test")
    
    print("\n[SUCCESS] Semua gambar berhasil di-resize dan disimpan di folder 'data_processed'!")