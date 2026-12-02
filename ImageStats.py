import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Анализ технических характеристик изображений.")
    parser.add_argument("source_dir", help="Папка с классами (например, ./images/Apple)")
    args = parser.parse_args()

    source_path = Path(args.source_dir).expanduser().resolve()
    if not source_path.is_dir():
        print(f"[error] Не найден каталог: {source_path}", file=sys.stderr)
        sys.exit(1)

    classes = [d for d in source_path.iterdir() if d.is_dir()]
    
    print(f"{'Класс':<25} | {'Кол-во':<6} | {'Ср. разрешение':<15} | {'Ср. яркость':<12} | {'Ср. контраст':<12}")
    print("-" * 80)

    for class_dir in sorted(classes):
        images = [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        
        sample = images[:50] if len(images) > 50 else images
        if not sample:
            continue

        widths, heights, brightnesses, contrasts = [], [], [], []

        for img_path in sample:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            
            h, w = img.shape
            widths.append(w)
            heights.append(h)
            
            brightnesses.append(np.mean(img))
            contrasts.append(np.std(img))

        if not widths:
            continue

        avg_res = f"{int(np.mean(widths))}x{int(np.mean(heights))}"
        avg_bright = f"{np.mean(brightnesses):.1f}"
        avg_contrast = f"{np.mean(contrasts):.1f}"

        print(f"{class_dir.name:<25} | {len(images):<6} | {avg_res:<15} | {avg_bright:<12} | {avg_contrast:<12}")

if __name__ == "__main__":
    main()