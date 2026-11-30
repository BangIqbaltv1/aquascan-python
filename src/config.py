import os

# === Path (semua di E:) ===
BASE_DIR   = r"E:\Tubes\aquascan"
DATA_DIR   = os.path.join(BASE_DIR, "data_processed")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Dataset ===
IMG_SIZE    = (224, 224)    # MobileNetV2 default
BATCH_SIZE  = 16            # kecilkan untuk hemat RAM
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15
SEED        = 42

# === Training ===
STAGE1_EPOCHS = 15          # Feature extraction
STAGE2_EPOCHS = 15          # Fine-tuning
STAGE1_LR     = 1e-3
STAGE2_LR     = 1e-5
FINE_TUNE_AT  = 100         # Layer MobileNetV2 mulai di-unfreeze

# === Preprocessing OpenCV ===
GAUSSIAN_KERNEL = (5, 5)
ADAPTIVE_BLOCK  = 11
ADAPTIVE_C      = 2
CANNY_THRESH1   = 50
CANNY_THRESH2   = 150

# === Model ===
MODEL_NAME  = "aquascan_mobilenetv2.keras"
TFLITE_NAME = "aquascan_mobilenetv2.tflite"
CLASS_NAMES_FILE = "class_names.txt"