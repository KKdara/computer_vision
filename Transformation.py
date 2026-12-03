import cv2
import argparse
import shutil
from pathlib import Path


TARGET_SIZE = (256, 256)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def transform_image(image: "cv2.Mat", image_path: Path, output_dir: Path) -> None:
   
    height, width = image.shape[:2]
    interpolation = (
        cv2.INTER_AREA
        if width > TARGET_SIZE[0] or height > TARGET_SIZE[1]
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(image, TARGET_SIZE, interpolation=interpolation)

    blur = cv2.blur(resized, (5, 5))

    contrasted = cv2.convertScaleAbs(resized, alpha=1.4, beta=0)

    gray = cv2.cvtColor(contrasted, cv2.COLOR_BGR2GRAY)
    thresh_adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    y1, y2 = 50, 200
    x1, x2 = 50, 200
    roi = resized[y1:y2, x1:x2]

    gray_blur = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_blur, 30, 100)

    results = {
        "resized": resized,
        "blur": blur,
        "contrast": contrasted,
        "threshold": thresh_adaptive,
        "roi": roi,
        "edges": edges,
    }

    stem = image_path.stem
    suffix = image_path.suffix if image_path.suffix.lower() in IMAGE_EXTS else ".png"

    for name, result in results.items():
        out_path = output_dir / f"{stem}_{name}{suffix}"
        cv2.imwrite(str(out_path), result)

    return results


def process_single(image_path: Path, output_dir: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"  [error] Не удалось прочитать: {image_path.name}")
        return

    h, w = image.shape[:2]
    print(f"  {image_path.name}: {w}x{h} -> {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    transform_image(image, image_path, output_dir)
    print(f"  [ok] Сохранено в {output_dir}")


def process_directory(src_dir: Path, dst_dir: Path, mask: bool = False) -> None:
  
    total = 0

    for class_dir in sorted(src_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            continue

        out_class_dir = dst_dir / class_dir.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n  Класс [{class_dir.name}]: {len(images)} изображений")

        for img_path in images:
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"    [warning] Пропуск {img_path.name}")
                continue

            if mask:
                
                resized = cv2.resize(
                    image, TARGET_SIZE,
                    interpolation=cv2.INTER_AREA if max(image.shape[:2]) > TARGET_SIZE[0] else cv2.INTER_CUBIC
                )
                out_path = out_class_dir / img_path.name
                cv2.imwrite(str(out_path), resized)
            else:
                transform_image(image, img_path, out_class_dir)

            total += 1

    print(f"\nОбработано: {total} изображений -> {dst_dir}")


def main():
    parser = argparse.ArgumentParser(description="Image Transformation")
    parser.add_argument("image", nargs="?", help="Путь к изображению (одиночный режим)")
    parser.add_argument("--src", help="Исходная папка с классами (пакетный режим)")
    parser.add_argument("--dst", help="Целевая папка для результатов (пакетный режим)")
    parser.add_argument("--mask", action="store_true",
                        help="Пакетный режим: сохранять только resize (без доп. трансформаций)")
    args = parser.parse_args()

    if args.src:
        src_path = Path(args.src).expanduser().resolve()
        if not src_path.is_dir():
            print(f"[error] Не найден каталог: {src_path}")
            return

        dst_path = Path(args.dst).expanduser().resolve() if args.dst else (
            Path("outputs/transformation") / src_path.name
        )

        print(f"\nПакетная обработка: {src_path}")
        print(f"Целевая папка    : {dst_path}")
        if args.mask:
            print("Режим --mask: только resize до 256x256")

        process_directory(src_path, dst_path, mask=args.mask)
        return

    if args.image:
        image_path = Path(args.image)
        if not image_path.is_file():
            print("Error: Image file not found!")
            return

        image = cv2.imread(str(image_path))
        if image is None:
            print("Error: Cannot read image!")
            return

        height, width = image.shape[:2]
        print(f"Original size: {width}x{height}")
        print(f"Resized size: {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

        output_dir = Path("outputs/transformation")
        output_dir.mkdir(parents=True, exist_ok=True)

        results = transform_image(image, image_path, output_dir)

        for name in results:
            out_path = output_dir / f"{image_path.stem}_{name}{image_path.suffix}"
            print(f"Saved: {out_path}")

        cv2.imshow("Original Image", image)
        for name, result in results.items():
            cv2.imshow(name.capitalize(), result)

        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    parser.print_help()


if __name__ == "__main__":
    main()