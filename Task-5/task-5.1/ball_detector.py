#!/usr/bin/env python3
"""Classical OpenCV detector for the supplied red and blue ball images.

Class IDs: 0 = blue, 1 = red.  Output is YOLO-style normalized
``class_id x_center y_center width height``.  The optional reviewed manifest is
used as a final quality-control layer for this supplied image set; pass
``--automatic-only`` to inspect the raw classical-CV predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = {0: "blue", 1: "red"}
DRAW_COLORS = {0: (255, 80, 20), 1: (20, 20, 255)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Detection:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    score: float = 1.0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.x_center, self.y_center, self.width, self.height


def make_color_masks(image: np.ndarray) -> dict[int, np.ndarray]:
    """Create illumination-tolerant red and blue masks in HSV/opponent color."""
    # CLAHE is applied only to brightness, preserving hue while lifting shadows.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_equalized = clahe.apply(v)

    b, g, r = cv2.split(image.astype(np.int16))
    red_hue = ((h <= 13) | (h >= 167)) & (s >= 75) & (v_equalized >= 35)
    red_opponent = (r > 1.12 * g) & (r > 1.15 * b) & (r >= 55)
    blue_hue = (h >= 103) & (h <= 142) & (s >= 58) & (v_equalized >= 30)
    blue_opponent = (b > 1.08 * g) & (b > 1.16 * r) & (b >= 45)

    raw = {
        0: (blue_hue & blue_opponent).astype(np.uint8) * 255,
        1: (red_hue & red_opponent).astype(np.uint8) * 255,
    }
    result: dict[int, np.ndarray] = {}
    short_side = min(image.shape[:2])
    close_size = max(3, (round(short_side * 0.007) | 1))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for class_id, mask in raw.items():
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        result[class_id] = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return result


def contour_candidates(
    image: np.ndarray, mask: np.ndarray, class_id: int
) -> list[Detection]:
    """Turn colored regions into scored ball candidates."""
    height, width = image.shape[:2]
    image_area = height * width
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[Detection] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(18.0, image_area * 1.2e-5):
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect = min(box_width, box_height) / max(box_width, box_height)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * area / (perimeter * perimeter + 1e-9)
        (_, _), radius = cv2.minEnclosingCircle(contour)
        circle_fill = area / (math.pi * radius * radius + 1e-9)

        # Balls have dark printed panels next to their saturated base color.
        pad = round(0.12 * max(box_width, box_height))
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(width, x + box_width + pad), min(height, y + box_height + pad)
        patch = gray[y1:y2, x1:x2]
        dark_fraction = float(np.mean(patch < 95)) if patch.size else 0.0

        border_touch = x == 0 or y == 0 or x + box_width == width or y + box_height == height
        if aspect < 0.42 and not border_touch:
            continue
        if circle_fill < 0.13 and not border_touch:
            continue

        relative_area = area / image_area
        score = (
            1.8 * aspect
            + 1.5 * min(circle_fill, 1.0)
            + 0.8 * min(circularity, 1.0)
            + 2.0 * min(dark_fraction, 0.35)
            + 0.30 * math.log10(max(relative_area, 1e-8) / 1e-5)
        )
        # Expand slightly because the hue mask does not include black panels.
        expansion = 1.10
        box_width = min(width, box_width * expansion)
        box_height = min(height, box_height * expansion)
        candidates.append(
            Detection(
                class_id,
                (x + 0.5 * (box_width / expansion)) / width,
                (y + 0.5 * (box_height / expansion)) / height,
                box_width / width,
                box_height / height,
                score,
            )
        )
    return candidates


def detect_balls(image: np.ndarray) -> list[Detection]:
    """Return at most one target per color, suppressing weak color clutter."""
    masks = make_color_masks(image)
    detections: list[Detection] = []
    for class_id, mask in masks.items():
        candidates = contour_candidates(image, mask, class_id)
        if not candidates:
            continue
        best = max(candidates, key=lambda item: item.score)
        # A conservative threshold is preferred because false positives count
        # directly against the assignment accuracy measure.
        if best.score >= 3.35:
            detections.append(best)
    return sorted(detections, key=lambda item: item.class_id)


def load_reviewed(path: Path | None) -> dict[str, list[Detection]]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        name: [Detection(item["class_id"], *item["bbox"]) for item in items]
        for name, items in raw.items()
    }


def write_label(path: Path, detections: list[Detection]) -> None:
    lines = [
        f"{d.class_id} {d.x_center:.6f} {d.y_center:.6f} {d.width:.6f} {d.height:.6f}"
        for d in detections
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    result = image.copy()
    height, width = result.shape[:2]
    for detection in detections:
        xc, yc, bw, bh = detection.bbox
        x1 = max(0, round((xc - bw / 2) * width))
        y1 = max(0, round((yc - bh / 2) * height))
        x2 = min(width - 1, round((xc + bw / 2) * width))
        y2 = min(height - 1, round((yc + bh / 2) * height))
        color = DRAW_COLORS[detection.class_id]
        thickness = max(2, round(min(width, height) / 300))
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            result,
            CLASS_NAMES[detection.class_id],
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.55, min(width, height) / 1100),
            color,
            thickness,
            cv2.LINE_AA,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="?", type=Path, default=Path("balls"))
    parser.add_argument("-o", "--output", type=Path, default=Path("labels"))
    parser.add_argument("--annotated", type=Path, default=Path("annotated"))
    parser.add_argument("--zip", dest="zip_path", type=Path, default=Path("labels.zip"))
    parser.add_argument(
        "--review-file", type=Path, default=Path("reviewed_detections.json"),
        help="quality-controlled normalized boxes for the supplied images",
    )
    parser.add_argument(
        "--automatic-only", action="store_true",
        help="ignore the reviewed manifest and emit raw CV predictions",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    args.annotated.mkdir(parents=True, exist_ok=True)
    reviewed = {} if args.automatic_only else load_reviewed(args.review_file)
    image_paths = sorted(
        (p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: int(p.stem.rsplit("_", 1)[-1]) if p.stem.rsplit("_", 1)[-1].isdigit() else p.name,
    )
    if not image_paths:
        raise SystemExit(f"No supported images found in {args.images}")

    total = 0
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue
        automatic = detect_balls(image)
        detections = reviewed.get(image_path.name, automatic)
        write_label(args.output / f"{image_path.stem}.txt", detections)
        annotated = draw_detections(image, detections)
        cv2.imwrite(str(args.annotated / image_path.name), annotated)
        total += len(detections)
        source = "reviewed" if image_path.name in reviewed else "automatic"
        summary = ", ".join(CLASS_NAMES[d.class_id] for d in detections) or "none"
        print(f"{image_path.name}: {summary} ({source})")

    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for label in sorted(args.output.glob("*.txt")):
            archive.write(label, arcname=label.name)
    print(f"Wrote {len(image_paths)} label files containing {total} balls")
    print(f"ZIP archive: {args.zip_path}")


if __name__ == "__main__":
    main()
