import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def apply_augmentations(img_path: Path):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise ValueError(f"Не удалось прочитать изображение: {img_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    augmentations = {}

    augmentations["Flip"] = cv2.flip(img_rgb, 1)

    center = (w // 2, h // 2)
    rot_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)
    augmentations["Rotate"] = cv2.warpAffine(img_rgb, rot_matrix, (w, h), borderValue=(255, 255, 255))

    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    pts2 = np.float32([[0, 0], [int(w * 0.9), 0], [0, h], [w, h]])
    skew_matrix = cv2.getPerspectiveTransform(pts1, pts2)
    augmentations["Skew"] = cv2.warpPerspective(img_rgb, skew_matrix, (w, h), borderValue=(255, 255, 255))

    shear_matrix = np.float32([[1, 0.2, 0], [0, 1, 0]])
    augmentations["Shear"] = cv2.warpAffine(img_rgb, shear_matrix, (int(w * 1.2), h), borderValue=(255, 255, 255))

    crop_h, crop_w = int(h * 0.8), int(w * 0.8)
    start_y, start_x = (h - crop_h) // 2, (w - crop_w) // 2
    cropped = img_rgb[start_y:start_y+crop_h, start_x:start_x+crop_w]
    augmentations["Crop"] = cv2.resize(cropped, (w, h))

    x, y = np.meshgrid(np.arange(w), np.arange(h))
    x_shift = (x + 15 * np.sin(y / 30.0)).astype(np.float32)
    y_shift = (y + 15 * np.sin(x / 30.0)).astype(np.float32)
    augmentations["Distortion"] = cv2.remap(img_rgb, x_shift, y_shift, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    return augmentations, img_rgb

def main():
    parser = argparse.ArgumentParser(description="Аугментация одного изображения.")
    parser.add_argument("image_path", help="Путь к исходному изображению")
    args = parser.parse_args()

    img_path = Path(args.image_path).expanduser().resolve()
    if not img_path.is_file():
        print(f"[error] Файл не найден: {img_path}", file=sys.stderr)
        sys.exit(1)

    try:
        augmentations, original = apply_augmentations(img_path)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)

    stem = img_path.stem
    ext = img_path.suffix
    out_dir = img_path.parent

    print(f"\nОбработка: {img_path.name}")
    for name, aug_img in augmentations.items():
        out_name = f"{stem}_{name}{ext}"
        out_path = out_dir / out_name
        cv2.imwrite(str(out_path), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
        print(f"  [ok] Сохранено в датасет: {out_name}")

    project_root = Path(__file__).resolve().parent
    grid_dir = project_root / "outputs" / "augmentation_grids"
    grid_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    axes = axes.flatten()

    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, (name, aug_img) in enumerate(augmentations.items(), start=1):
        axes[i].imshow(aug_img)
        axes[i].set_title(name)
        axes[i].axis("off")

    axes[-1].axis("off")
    plt.tight_layout()
    
    grid_path = grid_dir / f"{stem}_augmentation_grid.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    print(f"  [ok] Сетка для отчета сохранена: {grid_path}")
    plt.close(fig)

if __name__ == "__main__":
    main()