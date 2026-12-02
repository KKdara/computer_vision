import argparse
import random
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np

def get_brightness(img_path):
    """Возвращает среднюю яркость картинки (0-255)."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 128.0
    return float(np.mean(img))

def main():
    parser = argparse.ArgumentParser(description="Разделение датасета на Train/Test.")
    parser.add_argument("source_dir", help="Исходная папка (например, ./images/Apple)")
    parser.add_argument("--outdir", default="./dataset_split", help="Куда сохранить результат")
    parser.add_argument("--ratio", type=float, default=0.8, help="Доля Train (по умолчанию 0.8 = 80%)")
    parser.add_argument("--seed", type=int, default=42, help="Сид для воспроизводимости")
    parser.add_argument("--stratify-by-brightness", action="store_true", 
                        help="Если указано, картинки будут делиться с учетом их яркости")
    args = parser.parse_args()

    source_path = Path(args.source_dir).expanduser().resolve()
    if not source_path.is_dir():
        print(f"[error] Не найден каталог: {source_path}", file=sys.stderr)
        sys.exit(1)

    dataset_name = source_path.name
    out_path = Path(args.outdir).expanduser().resolve()
    train_dir = out_path / f"{dataset_name}_train"
    test_dir = out_path / f"{dataset_name}_test"

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    classes = [d for d in source_path.iterdir() if d.is_dir()]
    
    print(f"\nРазделение датасета [{dataset_name}]: Train = {args.ratio*100:.0f}%, Test = {(1-args.ratio)*100:.0f}%")
    if args.stratify_by_brightness:
        print("Включена стратификация по яркости (bins).")
    print()

    total_train, total_test = 0, 0

    for class_dir in classes:
        class_name = class_dir.name
        
        images = [
            f for f in class_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and not any(suffix in f.stem for suffix in ["_Flip", "_Rotate", "_Skew", "_Shear", "_Crop", "_Distortion"])
        ]
        
        if not images:
            continue

        if args.stratify_by_brightness:
            img_with_brightness = [(img, get_brightness(img)) for img in images]
            
            img_with_brightness.sort(key=lambda x: x[1])
            
            num_bins = 5
            bin_size = len(img_with_brightness) // num_bins
            train_images, test_images = [], []
            
            for i in range(num_bins):
                start_idx = i * bin_size
                end_idx = (i + 1) * bin_size if i < num_bins - 1 else len(img_with_brightness)
                bin_imgs = [x[0] for x in img_with_brightness[start_idx:end_idx]]
                
                random.shuffle(bin_imgs)
                
                split_idx = int(len(bin_imgs) * args.ratio)
                train_images.extend(bin_imgs[:split_idx])
                test_images.extend(bin_imgs[split_idx:])
        else:
            random.shuffle(images)
            split_idx = int(len(images) * args.ratio)
            train_images = images[:split_idx]
            test_images = images[split_idx:]

        (train_dir / class_name).mkdir(exist_ok=True)
        (test_dir / class_name).mkdir(exist_ok=True)

        for img in train_images:
            shutil.copy2(img, train_dir / class_name / img.name)
        for img in test_images:
            shutil.copy2(img, test_dir / class_name / img.name)

        total_train += len(train_images)
        total_test += len(test_images)
        
        print(f"  {class_name:<20}: всего {len(images):>4} -> Train: {len(train_images):>4}, Test: {len(test_images):>4}")

    print("-" * 55)
    print(f"  ИТОГО: Train = {total_train}, Test = {total_test}")
    print(f"  Результат сохранен в: {out_path}")

if __name__ == "__main__":
    main()