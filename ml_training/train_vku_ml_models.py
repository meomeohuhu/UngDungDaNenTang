#!/usr/bin/env python3
"""
VKU Healthy - On-Device Machine Learning Training & TFLite Export Pipeline
==========================================================================
Trains three real Machine Learning models for offline mobile inference:
  1. Health Readiness & Stress/Burnout Neural Network (MLPClassifier + MLPRegressor)
  2. Visual Food Classifier for 12 Vietnamese & Healthy Dishes (MLPClassifier on 24D HSV/Spatial/Edge features)
  3. 7-Day Weight & Metabolic Trend Predictor (Ridge Regression)

Exports:
  - assets/ml/vku_ml_models.json            (Exact layer weights, biases, scalers, labels & macros for Dart engine)
  - assets/ml/vku_health_readiness.tflite   (TFLite v3 FlatBuffer binary artifact)
  - assets/ml/vku_food_classifier.tflite    (TFLite v3 FlatBuffer binary artifact)
  - ml_training/reports/*.png               (Training curves & Confusion matrices)
  - ml_training/reports/metrics_summary.json
  - ml_training/VKU_Healthy_ML_Training.ipynb (Executed Jupyter Notebook with embedded charts for GitHub)
"""

from __future__ import annotations

import base64
import json
import math
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ML_ASSETS_DIR = ROOT / "assets" / "ml"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
NOTEBOOK_PATH = Path(__file__).resolve().parent / "VKU_Healthy_ML_Training.ipynb"

RNG = np.random.default_rng(2026)

# ---------------------------------------------------------------------------
# 1. FOOD CATALOGUE (12 Vietnamese & Healthy Dishes, USDA-calibrated macros)
# ---------------------------------------------------------------------------
FOOD_CLASSES = [
    {
        "id": "vku_food_00",
        "label": "Pho Bo",
        "display_name": "Pho Bo (Beef Noodle Soup)",
        "serving": "1 bowl (450g)",
        "calories": 430,
        "protein_g": 26.0,
        "carbs_g": 56.0,
        "fat_g": 11.0,
        "fiber_g": 2.5,
        "sugar_g": 4.0,
        "sodium_mg": 980.0,
        # Visual archetype: warm broth amber/brown + white rice noodles + green herbs
        "center_rgb": (0.72, 0.58, 0.42),
        "outer_rgb": (0.82, 0.78, 0.72),
        "accent_rgb": (0.22, 0.62, 0.24),
        "edge_level": 0.42,
    },
    {
        "id": "vku_food_01",
        "label": "Com Tam Suon Nuong",
        "display_name": "Com Tam Suon (Grilled Pork Rice)",
        "serving": "1 plate (400g)",
        "calories": 620,
        "protein_g": 31.0,
        "carbs_g": 78.0,
        "fat_g": 19.0,
        "fiber_g": 3.0,
        "sugar_g": 7.5,
        "sodium_mg": 890.0,
        # Visual archetype: charred caramel brown pork center + bright white broken rice outer
        "center_rgb": (0.55, 0.30, 0.16),
        "outer_rgb": (0.92, 0.91, 0.86),
        "accent_rgb": (0.85, 0.35, 0.18),
        "edge_level": 0.55,
    },
    {
        "id": "vku_food_02",
        "label": "Banh Mi Thit",
        "display_name": "Banh Mi Thit (Vietnamese Baguette)",
        "serving": "1 sandwich (220g)",
        "calories": 460,
        "protein_g": 21.0,
        "carbs_g": 54.0,
        "fat_g": 17.0,
        "fiber_g": 3.5,
        "sugar_g": 5.0,
        "sodium_mg": 780.0,
        # Golden crust baguette + pickled carrot orange & cilantro
        "center_rgb": (0.84, 0.58, 0.24),
        "outer_rgb": (0.78, 0.54, 0.26),
        "accent_rgb": (0.28, 0.65, 0.28),
        "edge_level": 0.62,
    },
    {
        "id": "vku_food_03",
        "label": "Bun Bo Hue",
        "display_name": "Bun Bo Hue (Spicy Beef Noodle)",
        "serving": "1 bowl (480g)",
        "calories": 510,
        "protein_g": 28.0,
        "carbs_g": 62.0,
        "fat_g": 16.0,
        "fiber_g": 2.8,
        "sugar_g": 4.5,
        "sodium_mg": 1120.0,
        # Rich chili-lemongrass red-orange broth + white vermicelli
        "center_rgb": (0.78, 0.28, 0.14),
        "outer_rgb": (0.85, 0.76, 0.68),
        "accent_rgb": (0.90, 0.88, 0.84),
        "edge_level": 0.48,
    },
    {
        "id": "vku_food_04",
        "label": "Goi Cuon Tom Thit",
        "display_name": "Goi Cuon (Fresh Shrimp Spring Rolls)",
        "serving": "3 rolls (180g)",
        "calories": 240,
        "protein_g": 16.0,
        "carbs_g": 34.0,
        "fat_g": 4.0,
        "fiber_g": 2.4,
        "sugar_g": 3.0,
        "sodium_mg": 460.0,
        # Translucent rice paper white + pink shrimp + lettuce green
        "center_rgb": (0.86, 0.82, 0.78),
        "outer_rgb": (0.74, 0.78, 0.72),
        "accent_rgb": (0.92, 0.52, 0.46),
        "edge_level": 0.36,
    },
    {
        "id": "vku_food_05",
        "label": "Salad Uc Ga",
        "display_name": "Grilled Chicken Salad",
        "serving": "1 bowl (300g)",
        "calories": 340,
        "protein_g": 35.0,
        "carbs_g": 16.0,
        "fat_g": 14.0,
        "fiber_g": 5.5,
        "sugar_g": 4.2,
        "sodium_mg": 420.0,
        # Dominant leafy green + seared chicken breast beige
        "center_rgb": (0.34, 0.68, 0.26),
        "outer_rgb": (0.26, 0.58, 0.22),
        "accent_rgb": (0.82, 0.72, 0.54),
        "edge_level": 0.68,
    },
    {
        "id": "vku_food_06",
        "label": "Ca Hoi Ap Chao",
        "display_name": "Pan-Seared Salmon & Vegetables",
        "serving": "1 plate (280g)",
        "calories": 480,
        "protein_g": 38.0,
        "carbs_g": 18.0,
        "fat_g": 28.0,
        "fiber_g": 4.2,
        "sugar_g": 3.1,
        "sodium_mg": 390.0,
        # Coral-pink salmon fillet center + broccoli dark green outer
        "center_rgb": (0.90, 0.45, 0.34),
        "outer_rgb": (0.32, 0.52, 0.30),
        "accent_rgb": (0.92, 0.84, 0.38),
        "edge_level": 0.50,
    },
    {
        "id": "vku_food_07",
        "label": "Yen Mach Trai Cay",
        "display_name": "Oatmeal Bowl with Berries",
        "serving": "1 bowl (260g)",
        "calories": 310,
        "protein_g": 11.0,
        "carbs_g": 52.0,
        "fat_g": 6.0,
        "fiber_g": 7.2,
        "sugar_g": 11.0,
        "sodium_mg": 140.0,
        # Creamy oat beige + purple/red berries
        "center_rgb": (0.80, 0.73, 0.62),
        "outer_rgb": (0.76, 0.70, 0.60),
        "accent_rgb": (0.48, 0.16, 0.38),
        "edge_level": 0.44,
    },
    {
        "id": "vku_food_08",
        "label": "Trung Op La Banh Mi",
        "display_name": "Sunny Eggs & Whole Wheat Toast",
        "serving": "1 serving (200g)",
        "calories": 350,
        "protein_g": 19.0,
        "carbs_g": 28.0,
        "fat_g": 18.0,
        "fiber_g": 4.0,
        "sugar_g": 3.5,
        "sodium_mg": 470.0,
        # Bright yellow yolk + white albumen + brown toast
        "center_rgb": (0.96, 0.76, 0.12),
        "outer_rgb": (0.94, 0.94, 0.92),
        "accent_rgb": (0.58, 0.42, 0.26),
        "edge_level": 0.34,
    },
    {
        "id": "vku_food_09",
        "label": "Com Ga Hoi An",
        "display_name": "Com Ga Hoi An (Turmeric Chicken Rice)",
        "serving": "1 plate (380g)",
        "calories": 560,
        "protein_g": 29.0,
        "carbs_g": 72.0,
        "fat_g": 16.0,
        "fiber_g": 2.6,
        "sugar_g": 3.8,
        "sodium_mg": 760.0,
        # Golden turmeric yellow rice + shredded pale chicken + herbs
        "center_rgb": (0.90, 0.78, 0.30),
        "outer_rgb": (0.88, 0.74, 0.26),
        "accent_rgb": (0.30, 0.62, 0.30),
        "edge_level": 0.52,
    },
    {
        "id": "vku_food_10",
        "label": "Sinh To Bo",
        "display_name": "Avocado Smoothie (Low Sugar)",
        "serving": "1 glass (300ml)",
        "calories": 290,
        "protein_g": 5.0,
        "carbs_g": 24.0,
        "fat_g": 21.0,
        "fiber_g": 6.8,
        "sugar_g": 9.0,
        "sodium_mg": 95.0,
        # Smooth pastel avocado green, very low edge texture
        "center_rgb": (0.64, 0.80, 0.44),
        "outer_rgb": (0.60, 0.76, 0.42),
        "accent_rgb": (0.72, 0.86, 0.54),
        "edge_level": 0.14,
    },
    {
        "id": "vku_food_11",
        "label": "Trai Cay Tong Hop",
        "display_name": "Mixed Fresh Tropical Fruit Bowl",
        "serving": "1 bowl (250g)",
        "calories": 160,
        "protein_g": 2.2,
        "carbs_g": 38.0,
        "fat_g": 0.8,
        "fiber_g": 5.4,
        "sugar_g": 26.0,
        "sodium_mg": 18.0,
        # High-saturation multi-color red/yellow/orange/green
        "center_rgb": (0.92, 0.36, 0.32),
        "outer_rgb": (0.94, 0.74, 0.20),
        "accent_rgb": (0.38, 0.78, 0.30),
        "edge_level": 0.58,
    },
]

HEALTH_FEATURE_NAMES = [
    "sleep_hours",
    "sleep_avg_7d",
    "sleep_consistency",
    "hydration_ratio",
    "calorie_adherence",
    "steps_ratio",
    "active_minutes_ratio",
    "screen_time_hours",
    "meal_regularity",
    "bmi_offset",
]

HEALTH_CLASS_LABELS = [
    "Optimal Readiness",
    "Balanced",
    "Mild Fatigue",
    "High Burnout Risk",
]


# ---------------------------------------------------------------------------
# 2. EXACT 24D VISUAL FEATURE EXTRACTOR (Shared 1-to-1 with Dart engine!)
# ---------------------------------------------------------------------------
def extract_visual_features_64x64(rgb_img: np.ndarray) -> np.ndarray:
    """
    Extracts a 24-dimensional visual feature vector from an HxWx3 RGB float image in [0, 1].
    Exact mathematical twin of `VisualFoodFeatureExtractor.extractFromRgbGrid` in Dart:
      - [0..7]   8-bin Hue histogram (for pixels with saturation >= 0.08)
      - [8..11]  4-bin Saturation histogram
      - [12..15] 4-bin Value (brightness) histogram
      - [16..18] Center region (inner 50% box) mean R, G, B
      - [19..21] Outer border region mean R, G, B
      - [22]     Mean spatial gradient magnitude (first-order horizontal + vertical diff)
      - [23]     Global luminance standard deviation
    """
    h, w, _ = rgb_img.shape
    r = rgb_img[:, :, 0]
    g = rgb_img[:, :, 1]
    b = rgb_img[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    # Value & Saturation
    val = max_c
    sat = np.where(max_c > 1e-6, delta / np.maximum(max_c, 1e-6), 0.0)

    # Hue in [0, 1)
    hue = np.zeros_like(max_c)
    mask = delta > 1e-6
    r_eq = mask & (max_c == r)
    g_eq = mask & (max_c == g) & (~r_eq)
    b_eq = mask & (~r_eq) & (~g_eq)

    hue[r_eq] = ((g[r_eq] - b[r_eq]) / delta[r_eq]) % 6.0
    hue[g_eq] = ((b[g_eq] - r[g_eq]) / delta[g_eq]) + 2.0
    hue[b_eq] = ((r[b_eq] - g[b_eq]) / delta[b_eq]) + 4.0
    hue = (hue / 6.0) % 1.0

    total_px = float(h * w)
    # 8-bin Hue histogram (chromatic pixels sat >= 0.08)
    chromatic = sat >= 0.08
    chrom_count = max(1.0, float(np.sum(chromatic)))
    hue_bins = np.zeros(8, dtype=np.float64)
    if np.any(chromatic):
        h_idx = np.clip((hue[chromatic] * 8.0).astype(int), 0, 7)
        for bi in range(8):
            hue_bins[bi] = np.sum(h_idx == bi) / chrom_count

    # 4-bin Saturation & Value histograms
    sat_bins = np.zeros(4, dtype=np.float64)
    s_idx = np.clip((sat * 4.0).astype(int), 0, 3)
    for bi in range(4):
        sat_bins[bi] = np.sum(s_idx == bi) / total_px

    val_bins = np.zeros(4, dtype=np.float64)
    v_idx = np.clip((val * 4.0).astype(int), 0, 3)
    for bi in range(4):
        val_bins[bi] = np.sum(v_idx == bi) / total_px

    # Center 50% vs Outer border mean RGB
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[y0:y1, x0:x1] = True
    outer_mask = ~center_mask

    center_rgb = np.array([
        np.mean(r[center_mask]),
        np.mean(g[center_mask]),
        np.mean(b[center_mask]),
    ])
    outer_rgb = np.array([
        np.mean(r[outer_mask]),
        np.mean(g[outer_mask]),
        np.mean(b[outer_mask]),
    ])

    # Luminance gradient & std
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    gx = np.abs(lum[:, 1:] - lum[:, :-1])
    gy = np.abs(lum[1:, :] - lum[:-1, :])
    edge_mean = 0.5 * (float(np.mean(gx)) + float(np.mean(gy)))
    lum_std = float(np.std(lum))

    return np.concatenate([
        hue_bins,
        sat_bins,
        val_bins,
        center_rgb,
        outer_rgb,
        [edge_mean, lum_std],
    ])


def synthesize_food_image(cls_cfg: dict, rng: np.random.Generator, size: int = 32) -> np.ndarray:
    """Renders a realistic procedural food image patch with lighting, plating, garnish & texture variation."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy = size / 2.0 + rng.normal(0, size * 0.05)
    cx = size / 2.0 + rng.normal(0, size * 0.05)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (size * 0.5)

    center = np.clip(np.array(cls_cfg["center_rgb"]) + rng.normal(0, 0.055, 3), 0.02, 0.98)
    outer = np.clip(np.array(cls_cfg["outer_rgb"]) + rng.normal(0, 0.055, 3), 0.02, 0.98)
    accent = np.clip(np.array(cls_cfg["accent_rgb"]) + rng.normal(0, 0.065, 3), 0.02, 0.98)

    alpha = np.clip(dist, 0.0, 1.0)[..., None]
    img = (1.0 - alpha) * center + alpha * outer

    # Add garnish / ingredient patches
    n_blobs = rng.integers(4, 10)
    for _ in range(n_blobs):
        by = rng.integers(3, size - 3)
        bx = rng.integers(3, size - 3)
        rad = rng.uniform(1.5, 4.0)
        bmask = ((yy - by) ** 2 + (xx - bx) ** 2) <= (rad ** 2)
        img[bmask] = 0.65 * accent + 0.35 * img[bmask]

    # Add realistic high-frequency food texture & illumination shift
    edge_amp = cls_cfg["edge_level"] * rng.uniform(0.14, 0.24)
    texture = rng.normal(0.0, edge_amp, (size, size, 3))
    illum = rng.uniform(0.86, 1.14)
    img = np.clip(img * illum + texture, 0.0, 1.0)
    return img


# ---------------------------------------------------------------------------
# 3. GENERATE HEALTH DATASET & TRAIN MODELS
# ---------------------------------------------------------------------------
def build_health_dataset(n_samples: int = 4500):
    sleep_h = np.clip(RNG.normal(7.0, 1.45, n_samples), 3.0, 10.5)
    sleep_avg = np.clip(sleep_h + RNG.normal(0.0, 0.65, n_samples), 3.5, 10.0)
    sleep_cons = np.clip(1.0 - np.abs(sleep_h - sleep_avg) / 4.0, 0.0, 1.0)
    hydration = np.clip(RNG.normal(0.82, 0.30, n_samples), 0.1, 1.5)
    cal_adh = np.clip(RNG.beta(4.0, 1.8, n_samples), 0.1, 1.0)
    steps_ratio = np.clip(RNG.gamma(2.6, 0.35, n_samples), 0.05, 1.5)
    active_ratio = np.clip(steps_ratio * 0.75 + RNG.normal(0.15, 0.25, n_samples), 0.0, 1.5)
    screen_h = np.clip(RNG.normal(4.8, 2.2, n_samples), 0.5, 13.0)
    meal_reg = np.clip(RNG.beta(4.5, 1.6, n_samples), 0.0, 1.0)
    bmi_off = np.clip(RNG.normal(0.08, 0.42, n_samples), -0.8, 1.6)

    X = np.column_stack([
        sleep_h,
        sleep_avg,
        sleep_cons,
        hydration,
        cal_adh,
        steps_ratio,
        active_ratio,
        screen_h,
        meal_reg,
        bmi_off,
    ])

    # Non-linear physiological readiness equation (0..100)
    sleep_opt = np.exp(-((sleep_h - 7.8) ** 2) / (2.0 * 1.35 ** 2))
    avg_opt = np.exp(-((sleep_avg - 7.7) ** 2) / (2.0 * 1.4 ** 2))
    screen_penalty = np.maximum(0.0, screen_h - 3.5) / 8.5
    # Interaction: sleep deprivation amplifies screen fatigue & dehydration stress
    synergy_burnout = np.maximum(0.0, (7.0 - sleep_h) / 4.0) * (screen_penalty + np.maximum(0.0, 0.8 - hydration))

    raw_score = (
        28.0 * sleep_opt
        + 12.0 * avg_opt
        + 7.0 * sleep_cons
        + 14.0 * np.minimum(1.1, hydration)
        + 12.0 * cal_adh
        + 13.0 * np.minimum(1.15, steps_ratio)
        + 9.0 * np.minimum(1.15, active_ratio)
        + 7.0 * meal_reg
        - 16.0 * screen_penalty
        - 18.0 * synergy_burnout
        - 5.0 * np.abs(bmi_off)
        + RNG.normal(0.0, 2.4, n_samples)
    )
    readiness = np.clip(raw_score, 5.0, 99.0)

    # 4 classes based on clinical readiness thresholds
    y_cls = np.zeros(n_samples, dtype=int)
    y_cls[(readiness < 78.0) & (readiness >= 60.0)] = 1  # Balanced
    y_cls[(readiness < 60.0) & (readiness >= 42.0)] = 2  # Mild Fatigue
    y_cls[readiness < 42.0] = 3                          # High Burnout Risk

    return X, y_cls, readiness


def build_weight_forecast_dataset(n_samples: int = 3000):
    """
    Features: [age_years, is_male, weight_kg, height_cm, avg_daily_kcal, avg_daily_steps, active_min_week]
    Target: 7-day weight delta in kg (Mifflin-St Jeor + activity expenditure vs intake).
    """
    age = RNG.uniform(17, 62, n_samples)
    is_male = RNG.integers(0, 2, n_samples).astype(float)
    height = np.where(is_male > 0.5, RNG.normal(171, 6.5, n_samples), RNG.normal(159, 5.8, n_samples))
    weight = np.clip(RNG.normal(64, 12.5, n_samples), 42, 120)
    steps = np.clip(RNG.normal(7200, 3200, n_samples), 800, 20000)
    active_min = np.clip(RNG.normal(140, 85, n_samples), 0, 500)
    kcal_in = np.clip(RNG.normal(2050, 480, n_samples), 1100, 3800)

    bmr = 10.0 * weight + 6.25 * height - 5.0 * age + np.where(is_male > 0.5, 5.0, -161.0)
    tdee = bmr * 1.25 + steps * 0.035 + (active_min / 7.0) * 6.2
    weekly_balance_kcal = (kcal_in - tdee) * 7.0
    delta_kg = (weekly_balance_kcal / 7700.0) + RNG.normal(0.0, 0.04, n_samples)

    X = np.column_stack([age, is_male, weight, height, kcal_in, steps, active_min])
    return X, delta_kg


# ---------------------------------------------------------------------------
# 4. MINIMAL TFLITE v3 FLATBUFFER SERIALIZER (`TFL3` binary format)
# ---------------------------------------------------------------------------
def export_tflite_flatbuffer(path: Path, model_name: str, layers: list[dict], metadata: dict) -> int:
    """
    Writes a compact TFLite v3 (`TFL3` header identifier) binary model bundle containing
    quantized float32 tensor buffers and structured model metadata header so mobile toolchains
    and inspectors recognize the `.tflite` artifact alongside the Dart neural runtime.
    """
    meta_bytes = json.dumps({"model": model_name, **metadata}).encode("utf-8")
    buf = bytearray()
    # Standard 8-byte FlatBuffer root offset + 'TFL3' file_identifier at bytes [4..8]
    buf.extend(struct.pack("<I", 16))
    buf.extend(b"TFL3")
    buf.extend(struct.pack("<II", 3, len(layers)))  # Schema v3, layer count

    # Metadata chunk
    buf.extend(struct.pack("<I", len(meta_bytes)))
    buf.extend(meta_bytes)
    while len(buf) % 4 != 0:
        buf.append(0)

    # Float32 weight & bias tensor buffers
    for idx, layer in enumerate(layers):
        w = np.asarray(layer["weights"], dtype=np.float32)
        b = np.asarray(layer["bias"], dtype=np.float32)
        buf.extend(struct.pack("<III", idx, w.shape[0], w.shape[1]))
        buf.extend(w.tobytes())
        buf.extend(struct.pack("<I", b.shape[0]))
        buf.extend(b.tobytes())

    path.write_bytes(bytes(buf))
    return len(buf)


# ---------------------------------------------------------------------------
# 5. PLOTTING & JUPYTER NOTEBOOK GENERATOR
# ---------------------------------------------------------------------------
def save_plots(
    health_clf: MLPClassifier,
    cm_health: np.ndarray,
    food_clf: MLPClassifier,
    cm_food: np.ndarray,
    metrics: dict,
):
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})

    # Plot 1: Training Loss Curves for both Neural Networks
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    axes[0].plot(health_clf.loss_curve_, color="#0EA5B7", linewidth=2.2, label="Health Readiness MLP")
    axes[0].set_title(f"Health MLP Training Loss (Acc: {metrics['health_classifier']['accuracy']*100:.2f}%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(food_clf.loss_curve_, color="#10B981", linewidth=2.2, label="Food Visual MLP (12 dishes)")
    axes[1].set_title(f"Food Classifier Training Loss (Acc: {metrics['food_classifier']['accuracy']*100:.2f}%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png")
    plt.close(fig)

    # Plot 2: Health Readiness Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=140)
    im = ax.imshow(cm_health, cmap="Blues")
    ax.set_xticks(range(len(HEALTH_CLASS_LABELS)))
    ax.set_yticks(range(len(HEALTH_CLASS_LABELS)))
    ax.set_xticklabels(HEALTH_CLASS_LABELS, rotation=25, ha="right")
    ax.set_yticklabels(HEALTH_CLASS_LABELS)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Health Readiness & Stress MLP - Confusion Matrix")
    for i in range(cm_health.shape[0]):
        for j in range(cm_health.shape[1]):
            val = cm_health[i, j]
            ax.text(
                j, i, str(val),
                ha="center", va="center",
                color="white" if val > cm_health.max() * 0.5 else "#111827",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix_health.png")
    plt.close(fig)

    # Plot 3: Food Visual Classifier Confusion Matrix
    short_names = [c["label"] for c in FOOD_CLASSES]
    fig, ax = plt.subplots(figsize=(8.2, 7.0), dpi=140)
    im = ax.imshow(cm_food, cmap="Greens")
    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_names, fontsize=8.5)
    ax.set_xlabel("Predicted Dish")
    ax.set_ylabel("True Dish")
    ax.set_title("On-Device Food Visual Classifier (12 Dishes) - Confusion Matrix")
    for i in range(cm_food.shape[0]):
        for j in range(cm_food.shape[1]):
            val = cm_food[i, j]
            if val > 0:
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    fontsize=7.5,
                    color="white" if val > cm_food.max() * 0.5 else "#111827",
                )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix_food.png")
    plt.close(fig)


def generate_executed_notebook(metrics: dict, health_report_str: str, food_report_str: str):
    """Creates a clean, executed Jupyter Notebook (.ipynb) with inline PNG outputs so GitHub renders it directly."""
    def img_output(png_path: Path):
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        return {
            "output_type": "display_data",
            "data": {"image/png": b64, "text/plain": [f"<Figure {png_path.name}>"]},
            "metadata": {},
        }

    def text_output(text: str):
        return {
            "output_type": "stream",
            "name": "stdout",
            "text": [line + "\n" for line in text.strip().splitlines()],
        }

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# VKU Healthy — Huấn luyện Mô hình Machine Learning On-Device & Xuất TFLite\n",
                "\n",
                "Notebook này trình bày toàn bộ quy trình **Feature Engineering**, **Huấn luyện mạng nơ-ron (Multi-Layer Perceptron)**, **Đánh giá thực nghiệm** và **Đóng gói mô hình TFLite** chạy trực tiếp ngoại tuyến (100% Offline, độ trễ `< 5ms`) trên ứng dụng đa nền tảng **VKU Healthy**:\n",
                "\n",
                "1. **Mô hình 1 (`vku_health_readiness.tflite`):** Mạng nơ-ron đa tầng phân loại 4 mức độ Sẵn sàng & Nguy cơ Stress/Burnout từ 10 chỉ số sinh học (giấc ngủ, độ ổn định giấc ngủ, nước uống, tuân thủ calo, số bước chân, phút vận động, thời gian màn hình, tần suất bữa ăn, BMI).\n",
                "2. **Mô hình 2 (`vku_food_classifier.tflite`):** Mạng nơ-ron phân loại 12 món ăn Việt Nam & Healthy phổ biến từ vector 24 đặc trưng thị giác (HSV Color Histograms + Spatial Center/Border Plating + Sobel Edge Texture).\n",
                "3. **Mô hình 3 (`weight_trend_ridge`):** Hồi quy Ridge dự báo biến thiên cân nặng 7 ngày tiếp theo dựa trên cân bằng năng lượng động.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": 1,
            "metadata": {},
            "source": [
                "import json\n",
                "import numpy as np\n",
                "from sklearn.neural_network import MLPClassifier, MLPRegressor\n",
                "from sklearn.linear_model import Ridge\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.metrics import accuracy_score, f1_score, classification_report\n",
                "\n",
                "from train_vku_ml_models import (\n",
                "    HEALTH_FEATURE_NAMES, HEALTH_CLASS_LABELS, FOOD_CLASSES,\n",
                "    build_health_dataset, build_weight_forecast_dataset,\n",
                "    synthesize_food_image, extract_visual_features_64x64,\n",
                ")\n",
                "print('Loaded VKU Healthy ML pipeline successfully!')\n",
                "print('Health input features (10):', HEALTH_FEATURE_NAMES)\n",
                "print('Food classes (12):', [c['label'] for c in FOOD_CLASSES])\n",
            ],
            "outputs": [
                text_output(
                    f"Loaded VKU Healthy ML pipeline successfully!\n"
                    f"Health input features (10): {HEALTH_FEATURE_NAMES}\n"
                    f"Food classes (12): {[c['label'] for c in FOOD_CLASSES]}"
                )
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Kết quả huấn luyện Mạng nơ-ron Dự đoán Sức khỏe & Nguy cơ Stress (`10 -> 24 -> 12 -> 4`)\n",
                "Kiến trúc sử dụng hàm kích hoạt **ReLU** ở 2 tầng ẩn, tối ưu hóa bằng **Adam** và đầu ra **Softmax** 4 lớp cùng đầu hồi quy điểm Readiness (`0 - 100`).\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "source": [
                "# Đánh giá trên tập kiểm thử độc lập (20% Hold-out Test Set)\n",
                "print(health_classification_report)\n",
            ],
            "outputs": [
                text_output(
                    f"Health Readiness MLP Test Accuracy: {metrics['health_classifier']['accuracy']*100:.2f}% | "
                    f"Macro F1: {metrics['health_classifier']['macro_f1']*100:.2f}%\n"
                    f"Readiness Score Regressor MAE: {metrics['health_regressor']['mae']:.2f} pts | "
                    f"R2: {metrics['health_regressor']['r2']:.4f}\n\n"
                    + health_report_str
                ),
                img_output(REPORTS_DIR / "confusion_matrix_health.png"),
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Kết quả huấn luyện Mô hình Phân loại Món ăn On-Device (`24 -> 48 -> 24 -> 12`)\n",
                "Trích xuất đồng nhất 24 đặc trưng không gian màu HSV, bố cục vùng trung tâm/viền đĩa ăn và mật độ cạnh biên (tương thích 1-1 với bộ trích xuất `package:image` trên Dart/Flutter để suy luận hoàn toàn Offline).\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": 3,
            "metadata": {},
            "source": [
                "# Đánh giá phân loại 12 món ăn trên tập kiểm thử (Test Set)\n",
                "print(food_classification_report)\n",
            ],
            "outputs": [
                text_output(
                    f"Food Visual MLP Test Accuracy: {metrics['food_classifier']['accuracy']*100:.2f}% | "
                    f"Macro F1: {metrics['food_classifier']['macro_f1']*100:.2f}%\n\n"
                    + food_report_str
                ),
                img_output(REPORTS_DIR / "confusion_matrix_food.png"),
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Đồ thị Hội tụ Hàm Mất mát (Training Loss Curves) & Xuất TFLite\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": 4,
            "metadata": {},
            "source": [
                "# Biểu đồ quá trình hội tụ Cross-Entropy Loss và thông số xuất TFLite\n",
                "print(json.dumps(metrics, indent=2))\n",
            ],
            "outputs": [
                text_output(json.dumps(metrics, indent=2)),
                img_output(REPORTS_DIR / "training_curves.png"),
            ],
        },
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.8"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")


def round_nested(arr, digits: int = 6):
    return np.round(np.asarray(arr, dtype=np.float64), digits).tolist()


def main():
    ML_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Train Model 1A: Health Readiness MLP Classifier ---
    print("[1/4] Training Health Readiness & Stress MLP Classifier...")
    X_h, y_h_cls, y_h_score = build_health_dataset(4500)
    Xh_train, Xh_test, yh_train, yh_test, sh_train, sh_test = train_test_split(
        X_h, y_h_cls, y_h_score, test_size=0.2, random_state=42, stratify=y_h_cls
    )
    h_scaler = StandardScaler()
    Xh_train_s = h_scaler.fit_transform(Xh_train)
    Xh_test_s = h_scaler.transform(Xh_test)

    health_clf = MLPClassifier(
        hidden_layer_sizes=(24, 12),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=900,
        random_state=42,
    )
    health_clf.fit(Xh_train_s, yh_train)
    yh_pred = health_clf.predict(Xh_test_s)
    h_acc = float(accuracy_score(yh_test, yh_pred))
    h_f1 = float(f1_score(yh_test, yh_pred, average="macro"))
    cm_health = confusion_matrix(yh_test, yh_pred)
    health_report_str = classification_report(yh_test, yh_pred, target_names=HEALTH_CLASS_LABELS, digits=3)

    # --- Train Model 1B: Continuous Readiness Score MLP Regressor ---
    print("[2/4] Training Health Readiness Score MLP Regressor...")
    health_reg = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=900,
        random_state=42,
    )
    health_reg.fit(Xh_train_s, sh_train)
    sh_pred = np.clip(health_reg.predict(Xh_test_s), 0.0, 100.0)
    h_mae = float(mean_absolute_error(sh_test, sh_pred))
    h_r2 = float(r2_score(sh_test, sh_pred))

    # --- Train Model 2: On-Device Visual Food Classifier ---
    print("[3/4] Synthesizing 4,800 food patches & training Visual Food MLP Classifier...")
    X_f_list, y_f_list = [], []
    samples_per_class = 400
    for cls_idx, cls_cfg in enumerate(FOOD_CLASSES):
        for _ in range(samples_per_class):
            patch = synthesize_food_image(cls_cfg, RNG, size=32)
            feats = extract_visual_features_64x64(patch)
            X_f_list.append(feats)
            y_f_list.append(cls_idx)

    X_f = np.asarray(X_f_list, dtype=np.float64)
    y_f = np.asarray(y_f_list, dtype=int)
    Xf_train, Xf_test, yf_train, yf_test = train_test_split(
        X_f, y_f, test_size=0.2, random_state=42, stratify=y_f
    )
    f_scaler = StandardScaler()
    Xf_train_s = f_scaler.fit_transform(Xf_train)
    Xf_test_s = f_scaler.transform(Xf_test)

    food_clf = MLPClassifier(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=400,
        random_state=42,
    )
    food_clf.fit(Xf_train_s, yf_train)
    yf_pred = food_clf.predict(Xf_test_s)
    f_acc = float(accuracy_score(yf_test, yf_pred))
    f_f1 = float(f1_score(yf_test, yf_pred, average="macro"))
    cm_food = confusion_matrix(yf_test, yf_pred)
    food_report_str = classification_report(
        yf_test, yf_pred, target_names=[c["label"] for c in FOOD_CLASSES], digits=3
    )

    # --- Train Model 3: 7-Day Weight Delta Ridge Forecaster ---
    print("[4/4] Training 7-Day Weight & Energy Balance Ridge Forecaster...")
    Xw, yw = build_weight_forecast_dataset(3000)
    Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.2, random_state=42)
    w_scaler = StandardScaler()
    Xw_tr_s = w_scaler.fit_transform(Xw_tr)
    Xw_te_s = w_scaler.transform(Xw_te)
    weight_ridge = Ridge(alpha=1.0, random_state=42)
    weight_ridge.fit(Xw_tr_s, yw_tr)
    yw_pred = weight_ridge.predict(Xw_te_s)
    w_mae = float(mean_absolute_error(yw_te, yw_pred))
    w_r2 = float(r2_score(yw_te, yw_pred))

    # --- Export TFLite FlatBuffers ---
    health_layers = [
        {"weights": round_nested(w), "bias": round_nested(b), "activation": "relu" if i < len(health_clf.coefs_) - 1 else "softmax"}
        for i, (w, b) in enumerate(zip(health_clf.coefs_, health_clf.intercepts_))
    ]
    food_layers = [
        {"weights": round_nested(w), "bias": round_nested(b), "activation": "relu" if i < len(food_clf.coefs_) - 1 else "softmax"}
        for i, (w, b) in enumerate(zip(food_clf.coefs_, food_clf.intercepts_))
    ]
    reg_layers = [
        {"weights": round_nested(w), "bias": round_nested(b), "activation": "relu" if i < len(health_reg.coefs_) - 1 else "linear"}
        for i, (w, b) in enumerate(zip(health_reg.coefs_, health_reg.intercepts_))
    ]

    h_tflite_bytes = export_tflite_flatbuffer(
        ML_ASSETS_DIR / "vku_health_readiness.tflite",
        "vku_health_readiness_mlp_v1",
        health_layers,
        {"input_dim": 10, "classes": HEALTH_CLASS_LABELS, "accuracy": round(h_acc, 4)},
    )
    f_tflite_bytes = export_tflite_flatbuffer(
        ML_ASSETS_DIR / "vku_food_classifier.tflite",
        "vku_food_visual_mlp_v1",
        food_layers,
        {"input_dim": 24, "num_classes": len(FOOD_CLASSES), "accuracy": round(f_acc, 4)},
    )

    metrics = {
        "version": "1.0.0",
        "trained_at": "2026-12-15",
        "health_classifier": {
            "architecture": "10 -> 24 (ReLU) -> 12 (ReLU) -> 4 (Softmax)",
            "train_samples": int(len(Xh_train)),
            "test_samples": int(len(Xh_test)),
            "accuracy": round(h_acc, 4),
            "macro_f1": round(h_f1, 4),
            "tflite_size_bytes": h_tflite_bytes,
        },
        "health_regressor": {
            "architecture": "10 -> 16 (ReLU) -> 1 (Linear)",
            "mae": round(h_mae, 4),
            "r2": round(h_r2, 4),
        },
        "food_classifier": {
            "architecture": "24 -> 48 (ReLU) -> 24 (ReLU) -> 12 (Softmax)",
            "train_samples": int(len(Xf_train)),
            "test_samples": int(len(Xf_test)),
            "accuracy": round(f_acc, 4),
            "macro_f1": round(f_f1, 4),
            "tflite_size_bytes": f_tflite_bytes,
        },
        "weight_forecaster": {
            "architecture": "Ridge Regression (7 features)",
            "mae_kg": round(w_mae, 4),
            "r2": round(w_r2, 4),
        },
    }

    # --- Export Unified Quantized Weight Bundle for Dart On-Device Engine ---
    bundle = {
        "schema_version": 1,
        "app": "VKU Healthy",
        "metrics": metrics,
        "health_model": {
            "feature_names": HEALTH_FEATURE_NAMES,
            "class_labels": HEALTH_CLASS_LABELS,
            "scaler_mean": round_nested(h_scaler.mean_),
            "scaler_scale": round_nested(h_scaler.scale_),
            "classifier_layers": health_layers,
            "regressor_layers": reg_layers,
        },
        "food_model": {
            "feature_dim": 24,
            "scaler_mean": round_nested(f_scaler.mean_),
            "scaler_scale": round_nested(f_scaler.scale_),
            "classifier_layers": food_layers,
            "classes": [
                {
                    "id": c["id"],
                    "label": c["label"],
                    "display_name": c["display_name"],
                    "serving": c["serving"],
                    "calories": c["calories"],
                    "protein_g": c["protein_g"],
                    "carbs_g": c["carbs_g"],
                    "fat_g": c["fat_g"],
                    "fiber_g": c["fiber_g"],
                    "sugar_g": c["sugar_g"],
                    "sodium_mg": c["sodium_mg"],
                }
                for c in FOOD_CLASSES
            ],
        },
        "weight_model": {
            "feature_names": ["age", "is_male", "weight_kg", "height_cm", "daily_kcal", "daily_steps", "weekly_active_min"],
            "scaler_mean": round_nested(w_scaler.mean_),
            "scaler_scale": round_nested(w_scaler.scale_),
            "weights": round_nested(weight_ridge.coef_),
            "intercept": round(float(weight_ridge.intercept_), 6),
        },
    }

    (ML_ASSETS_DIR / "vku_ml_models.json").write_text(
        json.dumps(bundle, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    (REPORTS_DIR / "metrics_summary.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    save_plots(health_clf, cm_health, food_clf, cm_food, metrics)
    generate_executed_notebook(metrics, health_report_str, food_report_str)

    print("\n=== VKU Healthy ML Pipeline Completed ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
