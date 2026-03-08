"""
predict.py
----------
Run inference on a single image from the command line.

Usage:
    python predict.py --image path/to/scan.jpg
"""

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array

from config import BEST_MODEL_PATH, IMG_SIZE, CLASS_NAMES


def predict(image_path: str) -> dict:
    model = tf.keras.models.load_model(BEST_MODEL_PATH)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    probs = model.predict(arr, verbose=0)[0]
    return {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to MRI image")
    args = parser.parse_args()

    results = predict(args.image)
    top     = max(results, key=results.get)

    print("\nClass probabilities:")
    for cls, prob in sorted(results.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 30)
        print(f"  {cls:<15} {prob:.4f}  {bar}")
    print(f"\n→ Predicted: {top}  ({results[top]*100:.1f}% confidence)\n")