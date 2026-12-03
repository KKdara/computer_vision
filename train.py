import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
import joblib

from Augmentation import apply_augmentations


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
AUG_SUFFIXES = ["_Flip", "_Rotate", "_Skew", "_Shear", "_Crop", "_Distortion", "_aug"]


def extract_features(img_path: Path):
    """Извлекает вектор признаков из изображения."""
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None

    img_resized = cv2.resize(img_bgr, (128, 128))

    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([img_hsv], [0], None, [32], [0, 180]).flatten()
    hist_s = cv2.calcHist([img_hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([img_hsv], [2], None, [32], [0, 256]).flatten()

    hist_h /= (hist_h.sum() + 1e-7)
    hist_s /= (hist_s.sum() + 1e-7)
    hist_v /= (hist_v.sum() + 1e-7)

    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    edge_density = edges.mean() / 255.0

    mean_br = gray.mean() / 255.0
    std_br = gray.std() / 255.0

    lower = np.array([5, 50, 25])
    upper = np.array([25, 255, 160])
    brown_mask = cv2.inRange(img_hsv, lower, upper)
    brown_ratio = brown_mask.mean() / 255.0

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(img_hsv, lower_green, upper_green)
    green_ratio = green_mask.mean() / 255.0

    features = np.concatenate([
        hist_h, hist_s, hist_v,
        [edge_density, mean_br, std_br, brown_ratio, green_ratio]
    ])
    return features


def collect_dataset(source_path: Path, augment: bool = True):

    X, y = [], []

    class_dirs = [d for d in source_path.iterdir() if d.is_dir()]
    if not class_dirs:
        raise ValueError(f"Не найдено подкаталогов-классов в {source_path}")

    for class_dir in sorted(class_dirs):
        images = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            and not any(s in f.stem for s in AUG_SUFFIXES)
        ]
        if not images:
            continue

        print(f"  Класс [{class_dir.name}]: {len(images)} оригинальных изображений")

        for img_path in images:
            feat = extract_features(img_path)
            if feat is not None:
                X.append(feat)
                y.append(class_dir.name)

            if augment:
                try:
                    augs, _ = apply_augmentations(img_path)
                    for aug_img in augs.values():
                        tmp = img_path.parent / f"__tmp_aug_{img_path.stem}.png"
                        cv2.imwrite(str(tmp), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                        feat_aug = extract_features(tmp)
                        if feat_aug is not None:
                            X.append(feat_aug)
                            y.append(class_dir.name)
                        tmp.unlink(missing_ok=True)
                except Exception as e:
                    print(f"    [warning] Аугментация {img_path.name}: {e}")

    return np.array(X), np.array(y)


def save_augmented_to_zip(source_path: Path, zip_path: Path):

    print("\nСоздание ZIP с аугментированными изображениями...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for class_dir in sorted(source_path.iterdir()):
            if not class_dir.is_dir():
                continue
            images = [
                f for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS
                and not any(s in f.stem for s in AUG_SUFFIXES)
            ]
            for img_path in images:
                arc_name = f"{class_dir.name}/{img_path.name}"
                zf.write(img_path, arc_name)

                try:
                    augs, _ = apply_augmentations(img_path)
                    for aug_name, aug_img in augs.items():
                        aug_arr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                        _, buf = cv2.imencode(img_path.suffix or ".jpg", aug_arr)
                        aug_arc = f"{class_dir.name}/{img_path.stem}_{aug_name}{img_path.suffix}"
                        zf.writestr(aug_arc, buf.tobytes())
                except Exception as e:
                    print(f"  [warning] {img_path.name}: {e}")

    print(f"  [ok] ZIP сохранён: {zip_path}")


def main():
    parser = argparse.ArgumentParser(description="Обучение классификатора болезней листьев.")
    parser.add_argument("source_dir", help="Папка с подкаталогами-классами")
    parser.add_argument("--model-out", default=None, help="Путь для сохранения модели (по умолчанию <папка>_model.pkl)")
    parser.add_argument("--zip-out", default=None, help="Путь для ZIP-архива (по умолчанию <папка>_augmented.zip)")
    parser.add_argument("--no-augment", action="store_true", help="Не использовать аугментацию при обучении")
    args = parser.parse_args()

    source_path = Path(args.source_dir).expanduser().resolve()
    if not source_path.is_dir():
        print(f"[error] Не найден каталог: {source_path}", file=sys.stderr)
        sys.exit(1)

    print(f"\nИзвлечение признаков из: {source_path}")
    try:
        X, y = collect_dataset(source_path, augment=not args.no_augment)
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)

    if len(X) == 0:
        print("[error] Не удалось извлечь признаки ни из одного изображения.", file=sys.stderr)
        sys.exit(1)

    print(f"\nВсего образцов: {len(X)}, классов: {len(set(y))}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    clf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)

    scores = cross_val_score(clf, X, y_enc, cv=5, scoring="accuracy")
    print(f"Cross-val accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    clf.fit(X, y_enc)

    model_out = args.model_out or "leaf_model.pkl"
    zip_out = args.zip_out or "augmented_dataset.zip"

    model_path = Path(model_out)
    joblib.dump({"model": clf, "label_encoder": le}, model_path)
    print(f"Модель сохранена: {model_path}")

    zip_path = Path(zip_out)
    save_augmented_to_zip(source_path, zip_path)

    print("\nОбучение завершено!")


if __name__ == "__main__":
    main()