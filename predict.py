import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import joblib

from train import extract_features


def predict_image(img_path: Path, model_data: dict) -> tuple[str, float]:
    
    clf = model_data["model"]
    le = model_data["label_encoder"]

    feat = extract_features(img_path)
    if feat is None:
        raise ValueError(f"Не удалось прочитать изображение: {img_path}")

    feat = feat.reshape(1, -1)
    proba = clf.predict_proba(feat)[0]
    pred_idx = np.argmax(proba)
    pred_class = le.inverse_transform([pred_idx])[0]
    confidence = proba[pred_idx]

    return pred_class, confidence


def main():
    parser = argparse.ArgumentParser(description="Предсказание болезни листа.")
    parser.add_argument("image", help="Путь к изображению листа")
    parser.add_argument("--model", default="leaf_model.pkl", help="Путь к файлу модели")
    args = parser.parse_args()

    img_path = Path(args.image).expanduser().resolve()
    if not img_path.is_file():
        print(f"[error] Файл не найден: {img_path}", file=sys.stderr)
        sys.exit(1)

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"[error] Модель не найдена: {model_path}", file=sys.stderr)
        print("Сначала запустите: python train.py <папка_с_классами>", file=sys.stderr)
        sys.exit(1)

    model_data = joblib.load(model_path)

    try:
        pred_class, confidence = predict_image(img_path, model_data)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\nИзображение : {img_path.name}")
    print(f"Предсказание: {pred_class}")
    print(f"Уверенность : {confidence * 100:.1f}%")

    clf = model_data["model"]
    le = model_data["label_encoder"]
    feat = extract_features(img_path).reshape(1, -1)
    proba = clf.predict_proba(feat)[0]

    print("\nВероятности по классам:")
    for cls, p in sorted(zip(le.classes_, proba), key=lambda x: -x[1]):
        
        print(f"  {cls:<30} {p * 100:5.1f}%")


if __name__ == "__main__":
    main()