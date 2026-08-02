"""Product-classification and face-recognition inference services."""

from __future__ import annotations

import io
import json
import pickle
from pathlib import Path
from typing import Any


PRODUCT_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


class ProductClassifierService:
    """Load the MobileNetV2 product classifier and classify uploaded images."""

    def __init__(self, model_path: Path) -> None:
        import tensorflow as tf

        self.tf = tf
        try:
            self.model = tf.keras.models.load_model(model_path, compile=False)
        except TypeError as error:
            # TensorFlow/Keras 3 no longer accepts the input_axes/output_axes
            # initializer keys emitted by some older Keras H5 saves. Recreate the
            # architecture from a minimally patched config, then load its weights.
            if "input_axes" not in str(error) and "output_axes" not in str(error):
                raise
            self.model = self._load_legacy_h5_model(model_path)
        self.image_height = int(self.model.input_shape[1])
        self.image_width = int(self.model.input_shape[2])

    def _load_legacy_h5_model(self, model_path: Path) -> Any:
        """Load weights from an older Keras H5 file under modern TensorFlow."""
        import h5py

        with h5py.File(model_path, "r") as model_file:
            model_config = model_file.attrs["model_config"]
        if isinstance(model_config, bytes):
            model_config = model_config.decode("utf-8")

        config = json.loads(model_config)

        def remove_legacy_config(value: Any) -> None:
            if isinstance(value, dict):
                for legacy_key in (
                    "input_axes",
                    "output_axes",
                    "renorm",
                    "renorm_clipping",
                    "renorm_momentum",
                    "quantization_config",
                ):
                    value.pop(legacy_key, None)
                for nested_value in value.values():
                    remove_legacy_config(nested_value)
            elif isinstance(value, list):
                for nested_value in value:
                    remove_legacy_config(nested_value)

        remove_legacy_config(config)
        # H5 files written by older Keras name graph models "Functional".
        # Keras 3 keeps that implementation internal, so explicitly provide it.
        from keras.src.models.functional import Functional

        model = self.tf.keras.models.model_from_json(
            json.dumps(config), custom_objects={"Functional": Functional}
        )
        model.load_weights(model_path)
        return model

    def classify(self, file_bytes: bytes) -> dict[str, Any]:
        from PIL import Image

        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        image = image.resize((self.image_width, self.image_height))
        array = self.tf.keras.utils.img_to_array(image).astype("float32") / 255.0
        probabilities = self.model.predict(self.tf.expand_dims(array, axis=0), verbose=0)[0]
        predicted_index = int(self.tf.argmax(probabilities).numpy())

        return {
            "predicted_category": PRODUCT_CLASSES[predicted_index],
            "confidence_score": round(float(probabilities[predicted_index]), 4),
        }


class FaceRecognitionService:
    """Compare a detected face with the stored LFW demonstration encodings."""

    def __init__(self, database_path: Path, tolerance: float = 0.5) -> None:
        import face_recognition

        self.face_recognition = face_recognition
        with database_path.open("rb") as database_file:
            self.database = pickle.load(database_file)
        self.tolerance = tolerance

    def recognize(self, file_bytes: bytes) -> dict[str, Any]:
        image = self.face_recognition.load_image_file(io.BytesIO(file_bytes), mode="RGB")
        locations = self.face_recognition.face_locations(image, model="hog")
        if not locations:
            return {"status": "no_face_detected", "returning_customer": False}

        encoding = self.face_recognition.face_encodings(image, known_face_locations=locations)[0]
        distances = self.face_recognition.face_distance(self.database["encodings"], encoding)
        best_index = int(distances.argmin())
        distance = float(distances[best_index])

        if distance > self.tolerance:
            return {
                "status": "unknown_customer",
                "returning_customer": False,
                "match_distance": round(distance, 4),
            }

        return {
            "status": "recognized",
            "customer_id": self.database["ids"][best_index],
            "customer_name": self.database["names"][best_index],
            "returning_customer": True,
            "match_distance": round(distance, 4),
        }
