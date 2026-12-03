
import cv2
import argparse
import numpy as np
from pathlib import Path


TARGET_SIZE = (256, 256)


def main():

    parser = argparse.ArgumentParser(
        description="Leaf and Lesion Segmentation"
    )

    parser.add_argument(
        "image",
        help="Path to input image"
    )

    args = parser.parse_args()
    image_path = Path(args.image)

    if not image_path.is_file():
        print("Error: Image file not found!")
        return

    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Cannot read image!")
        return

    print(
        "Original image size:",
        image.shape[1],
        "x",
        image.shape[0]
    )

    image = cv2.resize(image, TARGET_SIZE)

    height, width = image.shape[:2]

    mask = np.zeros((height, width), np.uint8)

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    margin = 5

    rectangle = (
        margin,
        margin,
        width - 2 * margin,
        height - 2 * margin
    )

    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    leaf_mask = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        leaf_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print("Error: Leaf contour not found!")
        return

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    leaf_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.drawContours(
        leaf_mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    segmented_leaf = cv2.bitwise_and(
        image,
        image,
        mask=leaf_mask
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower_lesion = np.array([5, 50, 25])
    upper_lesion = np.array([25, 255, 160])

    color_mask = cv2.inRange(
        hsv,
        lower_lesion,
        upper_lesion
    )

    lesion_mask = cv2.bitwise_and(
        color_mask,
        leaf_mask
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    lesion_mask = cv2.morphologyEx(
        lesion_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            lesion_mask,
            connectivity=8
        )
    )

    filtered_mask = np.zeros_like(lesion_mask)

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        aspect_ratio = (
            max(w, h) / max(1, min(w, h))
        )

        if area >= 4 and aspect_ratio <= 4:
            filtered_mask[labels == i] = 255

    lesion_mask = filtered_mask

    lesion_overlay = image.copy()

    lesion_overlay[lesion_mask > 0] = (0, 0, 255)

    lesion_overlay = cv2.addWeighted(
        image,
        0.7,
        lesion_overlay,
        0.3,
        0
    )

    overlay = image.copy()

    green = np.zeros_like(image)
    green[:, :] = (0, 255, 0)

    green_area = cv2.bitwise_and(
        green,
        green,
        mask=leaf_mask
    )

    overlay = cv2.addWeighted(
        image,
        0.7,
        green_area,
        0.3,
        0
    )

    output_dir = Path("outputs/segmentation")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "leaf_mask": leaf_mask,
        "segmented_leaf": segmented_leaf,
        "overlay": overlay,
        "lesion_mask": lesion_mask,
        "lesion_overlay": lesion_overlay
    }

    for name, result in results.items():

        output_path = output_dir / (
            f"{image_path.stem}_{name}.png"
        )

        cv2.imwrite(
            str(output_path),
            result
        )

        print(f"Saved: {output_path}")

    cv2.imshow("Original", image)
    cv2.imshow("Leaf Mask", leaf_mask)
    cv2.imshow("Segmented Leaf", segmented_leaf)
    cv2.imshow("Overlay", overlay)
    cv2.imshow("Lesion Mask", lesion_mask)
    cv2.imshow("Lesion Overlay", lesion_overlay)

    print("\nSegmentation completed!")
    print(f"Results saved to: {output_dir}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
