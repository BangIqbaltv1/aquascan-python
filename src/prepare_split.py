"""
Split dataset mentah menjadi train/val/test.
Input : data\raw\{6 folder kelas}\
Output: data\{train,val,test}\{6 folder kelas}\
"""
import os
import shutil
import random
from src import config


def split_dataset(raw_dir, train_ratio=0.7, val_ratio=0.15, seed=config.SEED):
    random.seed(seed)
    classes = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    print(f"[INFO] Kelas terdeteksi: {classes}")

    for split in ["train", "val", "test"]:
        for cls in classes:
            os.makedirs(os.path.join(config.DATA_DIR, split, cls), exist_ok=True)

    for cls in classes:
        cls_dir = os.path.join(raw_dir, cls)
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(images)
        n = len(images)
        n_train, n_val = int(n * train_ratio), int(n * val_ratio)
        splits = {
            "train": images[:n_train],
            "val":   images[n_train:n_train + n_val],
            "test":  images[n_train + n_val:],
        }
        for split, files in splits.items():
            for f in files:
                shutil.copy2(os.path.join(cls_dir, f),
                            os.path.join(config.DATA_DIR, split, cls, f))
        print(f"  [{cls:<25s}] total={n:4d} | train={n_train:4d} | val={n_val:3d} | test={n - n_train - n_val:3d}")

    print("[OK] Split selesai.")


if __name__ == "__main__":
    split_dataset(os.path.join(config.DATA_DIR, "raw"))