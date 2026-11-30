import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from src import config
from src.dataset_loader import load_all_splits

# Ukuran input untuk InceptionV3 adalah 299x299
INCEPTION_SIZE = (299, 299)

def build_inception_model(num_classes):
    base_model = InceptionV3(input_shape=(*INCEPTION_SIZE, 3), include_top=False, weights="imagenet")
    base_model.trainable = False # Stage 1: Feature Extraction

    inputs = tf.keras.Input(shape=(*INCEPTION_SIZE, 3))
    # Preprocessing khusus InceptionV3
    x = tf.keras.applications.inception_v3.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    return Model(inputs, outputs, name="AquaScan_InceptionV3"), base_model

def main():
    print("=== Load Dataset (dengan Augmentasi) ===")
    # Karena Inception butuh 299x299, kita override sementara IMG_SIZE di config
    original_size = config.IMG_SIZE
    config.IMG_SIZE = INCEPTION_SIZE
    
    # Gunakan ImageDataGenerator untuk augmentasi
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Validasi tidak perlu augmentasi
    val_datagen = ImageDataGenerator()
    
    train_dir = os.path.join(config.DATA_DIR, "train")
    val_dir = os.path.join(config.DATA_DIR, "val")
    
    train_generator = train_datagen.flow_from_directory(
        train_dir, target_size=INCEPTION_SIZE, batch_size=config.BATCH_SIZE, class_mode='sparse')
    
    val_generator = val_datagen.flow_from_directory(
        val_dir, target_size=INCEPTION_SIZE, batch_size=config.BATCH_SIZE, class_mode='sparse', shuffle=False)
    
    class_names = list(train_generator.class_indices.keys())
    num_classes = len(class_names)
    print(f"Kelas: {class_names}")

    # Hitung Class Weights (atasi imbalance)
    y_train = train_generator.classes
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {i: w for i, w in enumerate(weights)}

    print("\n=== Build Model InceptionV3 ===")
    model, base_model = build_inception_model(num_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), 
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # Callbacks
    cb = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    print("\n=== Stage 1: Feature Extraction (Augmentasi) ===")
    h1 = model.fit(
        train_generator, validation_data=val_generator,
        epochs=15, class_weight=class_weight, callbacks=cb
    )

    print("\n=== Stage 2: Fine-Tuning (Layer Akhir) ===")
    base_model.trainable = True
    for layer in base_model.layers[:200]: # Unfreeze 200 layer terakhir
        layer.trainable = False
        
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), 
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    
    h2 = model.fit(
        train_generator, validation_data=val_generator,
        epochs=10, class_weight=class_weight, callbacks=cb
    )

    # Simpan Model
    model_path = os.path.join(config.MODEL_DIR, "aquascan_inceptionv3.keras")
    model.save(model_path)
    print(f"\n[OK] Model InceptionV3 disimpan: {model_path}")
    
    # Kembalikan config ke semula
    config.IMG_SIZE = original_size

if __name__ == "__main__":
    main()