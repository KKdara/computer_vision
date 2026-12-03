import argparse
import sys
from pathlib import Path

import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report

from train import extract_features

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser(description="Предсказание болезни листа + оценка на тесте.")
    parser.add_argument("image", help="Путь к изображению или папке с классами (тест)")
    parser.add_argument("--model", default=None, help="Путь к файлу модели (по умолчанию <папка>_model.pkl)")
    args = parser.parse_args()

    target = Path(args.image).expanduser().resolve()
    model_path = Path(args.model or "leaf_model.pkl")

    if not model_path.is_file():
        print(f"Модель не найдена: {model_path}", file=sys.stderr)
        print("Сначала запустите: python3 train.py <папка_с_классами>", file=sys.stderr)
        sys.exit(1)

    model_data = joblib.load(model_path)
    clf = model_data["model"]
    le = model_data["label_encoder"]

    if target.is_file():
        feat = extract_features(target)
        if feat is None:
            print(f"Не удалось прочитать: {target}", file=sys.stderr)
            sys.exit(1)

        proba = clf.predict_proba(feat.reshape(1, -1))[0]
        pred_idx = np.argmax(proba)
        pred_class = le.inverse_transform([pred_idx])[0]
        confidence = proba[pred_idx]

        print(f"\nИзображение : {target.name}")
        print(f"Предсказание: {pred_class}")
        print(f"Уверенность : {confidence * 100:.1f}%")
        print("\nВероятности по классам:")
        for cls, p in sorted(zip(le.classes_, proba), key=lambda x: -x[1]):
            print(f"  {cls:<30} {p * 100:5.1f}%")

    elif target.is_dir():
        X, y_true = [], []
        for class_dir in sorted(target.iterdir()):
            if not class_dir.is_dir():
                continue
            images = [f for f in class_dir.iterdir()
                      if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
            for img_path in images:
                feat = extract_features(img_path)
                if feat is not None:
                    X.append(feat)
                    y_true.append(class_dir.name)

        if not X:
            print("Не найдено изображений.", file=sys.stderr)
            sys.exit(1)

        y_pred = le.inverse_transform(clf.predict(np.array(X)))
        acc = accuracy_score(y_true, y_pred)

        print(f"\nТочность на тестовой выборке: {acc * 100:.1f}%  ({len(X)} изображений)\n")
        print(classification_report(y_true, y_pred))

    else:
        print(f"Не найден файл или каталог: {target}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()