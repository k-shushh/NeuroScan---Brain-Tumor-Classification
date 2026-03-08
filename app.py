"""
app.py
------
Flask server — runs locally after you've downloaded bestmodel.h5 from Colab.

Usage:
    python app.py
Then open http://localhost:5000
"""

import os
import io
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from tensorflow.keras.models import load_model
from PIL import Image

from config import BEST_MODEL_PATH, IMG_SIZE, CLASS_NAMES, APP_PORT

BASE_DIR     = os.path.dirname(__file__)
FRONTEND_DIR = r"C:\Users\Supriya Gupta\Desktop\BrainTumor\frontend"  # <-- UPDATE THIS PATH!
SCANS_DIR    = r"C:\Users\Supriya Gupta\Desktop\BrainTumor\test_scans"  # <-- UPDATE THIS PATH!

app = Flask(__name__)

# ─── Load model once at startup ───────────────────────────────────────────────

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError(
        f"\n\nModel not found at: {BEST_MODEL_PATH}\n"
        "Train the model on Colab first, then download bestmodel.h5\n"
        "and place it in the models/ folder.\n"
    )

print("Loading model …")
model = load_model(BEST_MODEL_PATH)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
print("Model ready — starting server.\n")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/test_scans/<path:filename>")
def test_scans(filename):
    return send_from_directory(SCANS_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        probs  = model.predict(arr, verbose=0)[0]
        result = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Launch ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"NeuroScan running at http://localhost:{APP_PORT}")
    app.run(host="0.0.0.0", port=APP_PORT, debug=False)