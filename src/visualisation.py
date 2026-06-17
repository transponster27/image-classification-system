import matplotlib.pyplot as plt
import numpy as np
<<<<<<< HEAD
import torch

from pathlib import Path

from src.predict import CLASS_NAMES
=======
from src.predict import CLASS_NAMES

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
from src.logger import get_logger

logger = get_logger(__name__)

<<<<<<< HEAD
=======
from pathlib import Path

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
Path(
    "outputs/plots"
).mkdir(
    parents=True,
    exist_ok=True
)

<<<<<<< HEAD

def tensor_to_image(image):
    """
    Convert PyTorch image (C,H,W)
    to matplotlib format (H,W,C).
    """

    if torch.is_tensor(image):

        image = (
            image
            .detach()
            .cpu()
            .numpy()
        )

    if len(image.shape) == 3:

        # CHW -> HWC

        image = np.transpose(
            image,
            (1, 2, 0)
        )

    image = np.clip(
        image,
        0,
        1
    )

    return image


=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
def show_dataset_samples(
        X,
        y,
        rows=3,
        cols=3
):

    logger.info(
        "Displaying sample images"
    )

    fig = plt.figure(
        "Sample Dataset Images",
        figsize=(10, 10)
    )
<<<<<<< HEAD
=======
    print(y.shape)
    print(type(y[0]))
    print(y[0])
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

    for i in range(rows * cols):

        plt.subplot(
            rows,
            cols,
            i + 1
        )

<<<<<<< HEAD
        plt.imshow(
            tensor_to_image(
                X[i]
            )
        )

        plt.title(
            CLASS_NAMES[
                int(y[i])
            ]
        )

        plt.axis(
            "off"
        )
=======
        plt.imshow(X[i])

        plt.title(
            CLASS_NAMES[int(y[i])]
        )

        plt.axis("off")
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

    fig.tight_layout()

    fig.savefig(
        "outputs/plots/dataset_samples.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

<<<<<<< HEAD

=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
def show_correct_predictions(
        X_test,
        y_test,
        y_pred,
        n=9
):

    logger.info(
        "Displaying correct predictions"
    )

<<<<<<< HEAD
    if torch.is_tensor(y_test):

        y_test = (
            y_test
            .cpu()
            .numpy()
        )

    correct = np.where(
        y_pred == y_test
=======
    correct = np.where(
        y_pred == y_test.flatten()
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )[0]

    fig = plt.figure(
        "Correct Predictions",
<<<<<<< HEAD
        figsize=(10, 10)
    )

    for i, idx in enumerate(
        correct[:n]
    ):
=======
        figsize=(10,10)
    )

    for i, idx in enumerate(correct[:n]):
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

        plt.subplot(
            3,
            3,
<<<<<<< HEAD
            i + 1
        )

        plt.imshow(
            tensor_to_image(
                X_test[idx]
            )
        )

        plt.title(
            CLASS_NAMES[
                int(y_pred[idx])
            ]
        )

        plt.axis(
            "off"
        )

    fig.tight_layout()

=======
            i+1
        )

        plt.imshow(
            X_test[idx]
        )

        plt.title(
            f"{CLASS_NAMES[y_pred[idx]]}"
        )

        plt.axis("off")

    fig.tight_layout()
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    fig.savefig(
        "outputs/plots/correct_predictions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

<<<<<<< HEAD

=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
def show_misclassifications(
        X_test,
        y_test,
        y_pred,
        n=9
):

    logger.info(
        "Displaying errors"
    )

<<<<<<< HEAD
    if torch.is_tensor(y_test):

        y_test = (
            y_test
            .cpu()
            .numpy()
        )

    errors = np.where(
        y_pred != y_test
    )[0]

    fig = plt.figure(
        "Misclassifications",
        figsize=(12, 10)
    )

    for i, idx in enumerate(
        errors[:n]
    ):
=======
    errors = np.where(
        y_pred != y_test.flatten()
    )[0]

    fig = plt.figure(
        "Misclassifications",        
        figsize=(12,10)
    )

    for i, idx in enumerate(errors[:n]):
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

        plt.subplot(
            3,
            3,
<<<<<<< HEAD
            i + 1
        )

        plt.imshow(
            tensor_to_image(
                X_test[idx]
            )
        )

        actual = CLASS_NAMES[
            int(y_test[idx])
        ]

        predicted = CLASS_NAMES[
            int(y_pred[idx])
=======
            i+1
        )

        plt.imshow(
            X_test[idx]
        )

        actual = CLASS_NAMES[
            y_test[idx]]

        predicted = CLASS_NAMES[
            y_pred[idx]
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        ]

        plt.title(
            f"A:{actual}\nP:{predicted}"
        )

<<<<<<< HEAD
        plt.axis(
            "off"
        )
=======
        plt.axis("off")
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

    fig.tight_layout()

    fig.savefig(
        "outputs/plots/misclassifications.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


def plot_training_history(
        history
):

    logger.info(
        "Plotting training history"
    )

    fig = plt.figure(
        "Training History",
<<<<<<< HEAD
        figsize=(12, 5)
=======
        figsize=(12,5)
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    plt.plot(
        history["accuracy"],
        label="Train Accuracy"
    )

    plt.plot(
        history["val_accuracy"],
        label="Validation Accuracy"
    )

<<<<<<< HEAD
    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Accuracy"
    )
=======
    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

    plt.title(
        "Training vs Validation Accuracy"
    )

    plt.legend()
<<<<<<< HEAD

    fig.savefig(
        "outputs/plots/training_history.png",
        dpi=300,
        bbox_inches="tight"
=======
    fig.savefig(
    "outputs/plots/training_history.png",
    dpi=300,
    bbox_inches="tight"
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    plt.show()
    plt.close(fig)

<<<<<<< HEAD

=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
def plot_accuracy_loss(
        history
):

    logger.info(
        "Plotting accuracy and loss"
    )

    fig, axes = plt.subplots(
        1,
        2,
<<<<<<< HEAD
        figsize=(14, 5)
=======
        figsize=(14,5)
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    axes[0].plot(
        history["accuracy"]
    )

    axes[0].plot(
        history["val_accuracy"]
    )

    axes[0].set_title(
        "Accuracy"
    )

    axes[0].legend(
<<<<<<< HEAD
        [
            "Train",
            "Validation"
        ]
=======
        ["Train", "Validation"]
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    )

    axes[1].plot(
        history["loss"]
    )

    axes[1].plot(
        history["val_loss"]
    )

    axes[1].set_title(
        "Loss"
    )

    axes[1].legend(
<<<<<<< HEAD
        [
            "Train",
            "Validation"
        ]
    )

    fig.tight_layout()

    fig.savefig(
        "outputs/plots/accuracy_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)
=======
        ["Train", "Validation"]
    )
    fig.savefig(
    "outputs/plots/accuracy_loss.png",
    dpi=300,
    bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
