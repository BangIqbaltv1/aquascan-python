"""Training 2 tahap + class weights (atasi imbalance Chemical_pollution)."""
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import callbacks
from sklearn.utils.class_weight import compute_class_weight
from src import config
from src.dataset_loader import load_all_splits
from src.model import build_model, compile_stage1, compile_stage2


def get_callbacks(stage):
    return [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(config.MODEL_DIR, f"best_stage{stage}.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1),
    ]


def plot_history(h1, h2, save_path):
    import matplotlib
    matplotlib.use('Agg') # <-- Tambahkan ini agar tidak buka jendela
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    def combine(metric):
        return h1.history.get(metric, []) + h2.history.get(metric, [])

    epochs = range(1, len(combine("accuracy")) + 1)
    ax1.plot(epochs, combine("accuracy"), label="Train")
    ax1.plot(epochs, combine("val_accuracy"), label="Val")
    ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(True)
    
    ax2.plot(epochs, combine("loss"), label="Train")
    ax2.plot(epochs, combine("val_loss"), label="Val")
    ax2.set_title("Loss"); ax2.legend(); ax2.grid(True)
    
    boundary = len(h1.history["accuracy"])
    ax1.axvline(boundary, color="gray", linestyle="--")
    ax2.axvline(boundary, color="gray", linestyle="--")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close() # <-- Ganti plt.show() dengan plt.close()


def main():
    print("=== Load dataset ===")
    train_ds, val_ds, _, class_names = load_all_splits()
    num_classes = len(class_names)
    print(f"Kelas: {class_names}")

    # Hitung class weights (atasi imbalance)
    y_train = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {i: w for i, w in enumerate(weights)}
    print(f"[INFO] Class weights: {class_weight}")

    print("\n=== Build model ===")
    model, base_model = build_model(num_classes, fine_tune=False)

    print("\n=== Stage 1: Feature Extraction ===")
    compile_stage1(model)
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=config.STAGE1_EPOCHS,
                   class_weight=class_weight,
                   callbacks=get_callbacks(1))

    print("\n=== Stage 2: Fine-Tuning ===")
    base_model.trainable = True
    for layer in base_model.layers[:config.FINE_TUNE_AT]:
        layer.trainable = False
    compile_stage2(model)
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=config.STAGE2_EPOCHS,
                   class_weight=class_weight,
                   callbacks=get_callbacks(2))

    model.save(os.path.join(config.MODEL_DIR, config.MODEL_NAME))
    with open(os.path.join(config.MODEL_DIR, config.CLASS_NAMES_FILE), "w") as f:
        f.write("\n".join(class_names))
    print("[OK] Model & class names disimpan.")
    plot_history(h1, h2, os.path.join(config.OUTPUT_DIR, "training_history.png"))


if __name__ == "__main__":
    main()