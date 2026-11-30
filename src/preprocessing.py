"""
Modul preprocessing citra klasik (Visi Komputer):
- Grayscale
- Gaussian Blur
- Adaptive & Otsu Thresholding
- Canny Edge Detection
- Hough Line Transform (deteksi garis permukaan air)
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from src import config


def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(image):
    return cv2.GaussianBlur(image, config.GAUSSIAN_KERNEL, 0)


def apply_adaptive_threshold(gray):
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, config.ADAPTIVE_BLOCK, config.ADAPTIVE_C)


def apply_otsu_threshold(gray):
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh


def apply_canny(gray):
    return cv2.Canny(gray, config.CANNY_THRESH1, config.CANNY_THRESH2)


def detect_water_line_hough(edges):
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=60, maxLineGap=15)
    if lines is None:
        return None
    horizontal = [(x1, y1, x2, y2) for x1, y1, x2, y2 in (l[0] for l in lines)
                if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) < 10 or
                    abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) > 170]
    return max(horizontal, key=lambda l: max(l[1], l[3])) if horizontal else None


def preprocess_pipeline(image_bgr):
    gray     = to_grayscale(image_bgr)
    blurred  = apply_gaussian_blur(gray)
    adaptive = apply_adaptive_threshold(blurred)
    otsu     = apply_otsu_threshold(blurred)
    edges    = apply_canny(blurred)
    return {
        "original": image_bgr, "grayscale": gray, "blurred": blurred,
        "adaptive": adaptive, "otsu": otsu, "edges": edges,
        "water_line": detect_water_line_hough(edges),
    }


def visualize_pipeline(image_bgr, save_path=None):
    result = preprocess_pipeline(image_bgr)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    imgs = [
        ("Original", result["original"], None),
        ("Grayscale", result["grayscale"], "gray"),
        ("Gaussian Blur", result["blurred"], "gray"),
        ("Adaptive Threshold", result["adaptive"], "gray"),
        ("Canny Edge", result["edges"], "gray"),
        ("Water Line (Hough)", result["original"].copy(), None),
    ]
    for ax, (title, img, cmap) in zip(axes, imgs):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if cmap is None else img, cmap=cmap)
        ax.set_title(title); ax.axis("off")
    if result["water_line"] is not None:
        x1, y1, x2, y2 = result["water_line"]
        axes[5].plot([x1, x2], [y1, y2], color="red", linewidth=2)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return result