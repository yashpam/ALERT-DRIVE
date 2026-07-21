from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer


CLASS_IDS = {
    "yawn": 0,
    "no_yawn": 1,
    "Closed": 2,
    "Open": 3,
}


def build_dataset(data_dir: str, face_cascade_path: str | None = None, img_size: int = 145):
    dataset = []
    base_path = Path(data_dir)

    for folder_name, label in CLASS_IDS.items():
        folder_path = base_path / folder_name
        if not folder_path.exists():
            continue

        for image_path in sorted(folder_path.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue

            if face_cascade_path:
                face_cascade = cv2.CascadeClassifier(face_cascade_path)
                faces = face_cascade.detectMultiScale(image, 1.3, 5)
                if len(faces) == 0:
                    continue
                x, y, w, h = faces[0]
                image = image[y : y + h, x : x + w]

            image = cv2.resize(image, (img_size, img_size))
            dataset.append([image, label])

    if not dataset:
        raise ValueError(f"No valid images were found in {data_dir}")

    return np.array(dataset, dtype=object)


def prepare_data(dataset, test_size: float = 0.3):
    features = [item[0] for item in dataset]
    labels = [item[1] for item in dataset]

    features = np.array(features)
    features = features.reshape(-1, features.shape[1], features.shape[2], 3)

    label_binarizer = LabelBinarizer()
    labels = label_binarizer.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        random_state=42,
        test_size=test_size,
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare image data for the ALERT DRIVE project")
    parser.add_argument("--data-dir", default="data", help="Folder containing class subfolders")
    parser.add_argument("--face-cascade", default=None, help="Path to a Haar cascade XML file")
    parser.add_argument("--img-size", type=int, default=145, help="Target image size")
    args = parser.parse_args()

    dataset = build_dataset(args.data_dir, args.face_cascade, args.img_size)
    X_train, X_test, y_train, y_test = prepare_data(dataset)
    print(f"Dataset size: {len(dataset)}")
    print(f"Training shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print(f"Label shape: {y_train.shape}")
