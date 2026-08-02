"""Reusable OpenCV helpers used by the computer-vision portion of the project."""

from __future__ import annotations

import cv2
import numpy as np


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR image."""
    image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    return image


def basic_preprocess(image: np.ndarray, width: int = 640) -> dict[str, np.ndarray]:
    """Create grayscale, blurred, and Canny-edge representations of an image."""
    height = max(1, round(image.shape[0] * (width / image.shape[1])))
    resized = cv2.resize(image, (width, height))
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 150)
    return {"resized": resized, "grayscale": grayscale, "blurred": blurred, "edges": edges}


def haar_face_boxes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect face bounding boxes with OpenCV's bundled Haar cascade."""
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("OpenCV Haar cascade could not be loaded.")
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return [tuple(map(int, box)) for box in cascade.detectMultiScale(grayscale, 1.1, 5)]
