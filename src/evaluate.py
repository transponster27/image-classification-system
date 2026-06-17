import numpy as np
<<<<<<< HEAD
import torch

from sklearn.metrics import classification_report, confusion_matrix

import matplotlib.pyplot as plt
from pathlib import Path

from src.logger import get_logger
from src.data import load_dataset
from src.predict import CLASS_NAMES, load_trained_model

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

logger = get_logger(__name__)

def evaluate(
    model,
    test_loader
):
    """
    PyTorch evaluation pipeline.
    Uses DataLoader instead of raw numpy arrays.
    """

    logger.info("Evaluation started")

    # If loader not passed, create dataset
    if test_loader is None:
        _, test_loader = load_dataset()

    # Load PyTorch model
    model = load_trained_model()
    model.to(DEVICE)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)


    # Classification Report

    logger.info("Classification report generated")

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES
    )

    print(report)

    Path("outputs/reports").mkdir(parents=True, exist_ok=True)

    with open("outputs/reports/classification_report.txt", "w") as f:
        f.write(report)


    # Confusion Matrix

    logger.info("Confusion matrix generated")

    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(cm)

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))

    ax.set_xticklabels(CLASS_NAMES, rotation=45)
    ax.set_yticklabels(CLASS_NAMES)

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
=======
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
from src.logger import get_logger
from src.data import load_dataset
from pathlib import Path
import matplotlib.pyplot as plt
from src.predict import CLASS_NAMES

logger = get_logger(__name__)


def evaluate(
        X_test,
        y_test
):

    logger.info(
        "Evaluation started"
    )

    # _, X_test, _, y_test = load_dataset()

    model = load_model(
        "models/cifar10_cnn.keras"
    )

    predictions = model.predict(
        X_test,
        verbose=0
    )

    y_pred = np.argmax(
        predictions,
        axis=1
    )

    logger.info(
        "Classification report generated"
    )
    report = classification_report(
        y_test.flatten(),
        y_pred,
        target_names=CLASS_NAMES)

    print(report)

    Path(
        "outputs/reports"
    ).mkdir(
        parents=True,
        exist_ok=True
    )
    with open(
        "outputs/reports/classification_report.txt",
        "w"
    ) as f :
        f.write(report)        

    logger.info(
        "Confusion matrix generated"
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots(
    figsize=(10,8)
    )

    im = ax.imshow(cm)

    ax.set_xticks(
        np.arange(len(CLASS_NAMES))
    )

    ax.set_yticks(
        np.arange(len(CLASS_NAMES))
    )

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=45
    )

    ax.set_yticklabels(
        CLASS_NAMES
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.title(
        "Confusion Matrix"
    )

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    plt.colorbar(im)

    plt.tight_layout()

<<<<<<< HEAD
    plt.savefig("outputs/reports/confusion_matrix.png")
    plt.close()

    logger.info("Evaluation completed")

    return report, cm


=======
    plt.savefig(
        "outputs/reports/confusion_matrix.png"
    )

    plt.close()

    logger.info(
        "Evaluation completed"
    )
    
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
if __name__ == "__main__":
    evaluate()