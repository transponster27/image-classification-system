from pathlib import Path

import numpy as np
<<<<<<< HEAD
import torch

from PIL import Image

from src.logger import get_logger
from src.model import ResNet18
=======

from PIL import Image

from tensorflow.keras.models import load_model

from src.logger import get_logger
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

from src.unknown import (
    detect_unknown,
    calculate_entropy
)

logger = get_logger(__name__)

<<<<<<< HEAD
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
    "unknown"
]


def load_trained_model(
<<<<<<< HEAD
        model_path="models/best_resnet_cifar10.pth"
):
    """
    Load best trained model.
=======
        model_path="models/resnet_cifar10.keras"
):
    """
    Load trained CNN model.
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    """

    logger.info(
        f"Loading model from {model_path}"
    )

<<<<<<< HEAD
    model = ResNet18(
        num_classes=11
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)

    model.eval()

=======
    model = load_model(
        model_path
    )

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    logger.info(
        "Model loaded successfully"
    )

    return model


def load_external_image(
        image_path
):
    """
<<<<<<< HEAD
    Load image and preprocess
    for CIFAR prediction.
=======
    Load external image and
    preprocess it for CIFAR-10.
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    """

    logger.info(
        f"Loading image: {image_path}"
    )

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (32, 32)
    )

    image = np.array(
        image
<<<<<<< HEAD
    ).astype(
        np.float32
=======
    )

    image = image.astype(
        "float32"
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    ) / 255.0

    logger.info(
        f"Image shape: {image.shape}"
    )

    return image


<<<<<<< HEAD
def preprocess_image(
        image
):
    """
    Convert image to PyTorch tensor.

    Input:
        (32,32,3)

    Output:
        (1,3,32,32)
    """

    image = torch.tensor(
        image,
        dtype=torch.float32
    )

    image = image.permute(
        2,
        0,
        1
    )

    image = image.unsqueeze(
        0
    )

    image = image.to(
        DEVICE
    )

    return image


=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
def predict_single_image(
        model,
        image,
        confidence_threshold=0.60
):
    """
<<<<<<< HEAD
    Predict single image.
=======
    Predict a single image.

    Parameters
    ----------
    model : keras model

    image : ndarray
        Shape (32,32,3)

    Returns
    -------
    predicted_class : str

    confidence : float
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    """

    logger.info(
        "Running prediction"
    )

<<<<<<< HEAD
    image_tensor = preprocess_image(
        image
    )

    with torch.no_grad():

        outputs = model(
            image_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    probabilities_np = (
        probabilities
        .cpu()
        .numpy()
    )

    predicted_idx = int(
        np.argmax(
            probabilities_np
        )
    )

    confidence = float(
        np.max(
            probabilities_np
        )
    )

    entropy = calculate_entropy(
        probabilities_np
=======
    image = np.expand_dims(
        image,
        axis=0
    )

    probabilities = model.predict(
        image,
        verbose=0
    )

    predicted_idx = np.argmax(
        probabilities
    )

    confidence = float(
        np.max(probabilities)
    )

    entropy = calculate_entropy(
        probabilities
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    logger.info(
        f"Entropy={entropy:.4f}"
    )

    if detect_unknown(
<<<<<<< HEAD
            probabilities_np,
            threshold=confidence_threshold
    ):

        predicted_class = "unknown"

    else:

=======
            probabilities,
            threshold=confidence_threshold
    ):
        predicted_class = "unknown"

    else:
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        predicted_class = CLASS_NAMES[
            predicted_idx
        ]

    logger.info(
        f"Prediction={predicted_class}"
    )

    logger.info(
        f"Confidence={confidence:.4f}"
    )

    print("\nTop 3 Predictions\n")

    top3 = np.argsort(
<<<<<<< HEAD
        probabilities_np[0]
=======
        probabilities[0]
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )[-3:][::-1]

    for idx in top3:

        print(
            f"{CLASS_NAMES[idx]:12s}"
<<<<<<< HEAD
            f" : {probabilities_np[0][idx]:.4f}"
        )

    print(
        f"\nFinal Prediction : "
        f"{predicted_class}"
    )

    print(
        f"Confidence       : "
        f"{confidence:.4f}"
    )

    print(
        f"Entropy          : "
        f"{entropy:.4f}"
=======
            f" : {probabilities[0][idx]:.4f}"
        )

    print(
        f"\nFinal Prediction : {predicted_class}"
    )

    print(
        f"Confidence       : {confidence:.4f}"
    )

    print(
        f"Entropy          : {entropy:.4f}"
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    Path(
        "outputs/predictions"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        "outputs/predictions/predictions.log",
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            f"Prediction={predicted_class}, "
            f"Confidence={confidence:.4f}, "
            f"Entropy={entropy:.4f}\n"
        )

    return (
        predicted_class,
        confidence,
<<<<<<< HEAD
        probabilities_np
=======
        probabilities
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )


if __name__ == "__main__":

    model = load_trained_model()

    image = load_external_image(
        "inputs/sample_image.jpg"
    )

<<<<<<< HEAD
    prediction, confidence, _ = (
=======
    predicted_class, confidence = (
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        predict_single_image(
            model,
            image
        )
    )

    print(
<<<<<<< HEAD
        f"\nResult: {prediction}"
=======
        f"\nResult: {predicted_class}"
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    print(
        f"Confidence: {confidence:.4f}"
    )