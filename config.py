"""
config.py
---------
Central configuration for the Brain Tumor Classification app.
Only edit this file when you need to change paths or settings.
"""

import os

BASE_DIR = os.path.dirname(__file__)

# ─── Model ────────────────────────────────────────────────────────────────────
# After training on Colab, download bestmodel.h5 and place it here
BEST_MODEL_PATH = os.path.join(BASE_DIR, "models", "bestmodel.h5")

# ─── Dataset ──────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Glioma", "Meningioma", "NoTumor", "Pituitary"]
IMG_SIZE    = 224

# ─── App ──────────────────────────────────────────────────────────────────────
APP_PORT = 5000