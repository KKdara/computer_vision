import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

from Augmentation import apply_augmentations

def main():
    parser = argparse.ArgumentParser(description="Балансировка Train-выборки.")
    parser.add_argument("source_dir", help="Папка с классами (например, ./dataset_split/Apple_train)")
    parser.add_argument("--target", type=int, default=None, 
                        help="Целевое количество картинок на класс. Если не указано, берется максимум.")
    args = parser.parse_args()

    source_path = Path(args.source_dir).expanduser().resolve()
    if not source_path.is_dir():
        print(f"[error] Не найден каталог: {source_path}", file=sys.stderr)
        sys.exit(1)

    classes = {}
    for sub in source_path.iterdir():
        if sub.is_dir():
            images = [
                f for f in sub.iterdir() 
                if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
                and not any(s in f.stem for s in ["_Flip", "_Rotate", "_Skew", "_Shear", "_Crop", "_Distortion", "_aug"])
            ]
            if images:
                classes[sub.name] = images

    if not classes:
        print(f"[error] В каталоге {source_path} нет папок с оригинальными картинками.", file=sys.stderr)
        sys.exit(1)

    print("\nТекущее распределение в Train:")
    for name, imgs in sorted(classes.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"  {name:20s}: {len(imgs)}")

    max_count = max(len(imgs) for imgs in classes.values())
    target = args.target if args.target else max_count

    print(f"\nЦелевое количество на класс: {target}")
    print("Начинаем балансировку (это может занять время)...\n")

    for name, imgs in classes.items():
        current_count = len(imgs)
        if current_count >= target:
            print(f"  [{name}] Пропуск (уже {current_count} >= {target})")
            continue

        needed = target - current_count
        print(f"  [{name}] Не хватает {needed} картинок. Генерация...")

        added = 0
        img_idx = 0
        while added < needed:
            img_path = imgs[img_idx % len(imgs)]
            img_idx += 1

            try:
                augmentations, _ = apply_augmentations(img_path)
                
                for aug_name, aug_img in augmentations.items():
                    if added >= needed:
                        break
                    
                    out_name = f"{img_path.stem}_aug_{added+1}_{aug_name}{img_path.suffix}"
                    out_path = img_path.parent / out_name
                    
                    if not out_path.exists():
                        cv2.imwrite(str(out_path), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                        added += 1
            except Exception as e:
                print(f"    [warning] Ошибка при обработке {img_path.name}: {e}")

        print(f"  [{name}] Готово. Добавлено: {added} новых картинок.")

    print("\n[ok] Балансировка Train-выборки завершена!")

if __name__ == "__main__":
    main()