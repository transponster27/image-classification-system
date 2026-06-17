import os
<<<<<<< HEAD

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path
import pickle

import torch
import numpy as np

from src.logger import get_logger
=======
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

from src.data import load_dataset
from src.train import train
from src.evaluate import evaluate
<<<<<<< HEAD

from src.predict import (
    load_trained_model,
    load_external_image,
    predict_single_image
)

=======
from src.predict import load_trained_model
from src.predict import predict_single_image
from src.predict import load_external_image
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
from src.visualisation import (
    show_dataset_samples,
    show_correct_predictions,
    show_misclassifications,
    plot_training_history,
<<<<<<< HEAD
    plot_accuracy_loss
)

from src.error import show_errors

logger = get_logger(__name__)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


def loader_to_arrays(loader):
    """
    Convert DataLoader into tensors.
    """

    images = []
    labels = []

    for batch_images, batch_labels in loader:

        images.append(batch_images)
        labels.append(batch_labels)

    X = torch.cat(images, dim=0)
    y = torch.cat(labels, dim=0)

    return X, y


def get_predictions(
    model,
    test_loader
):
    """
    Predict entire test set.
    """

    all_predictions = []

    model.eval()

    with torch.no_grad():

        for images, _ in test_loader:

            images = images.to(
                DEVICE
            )

            outputs = model(
                images
            )

            preds = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                preds.cpu().numpy()
            )

    return np.array(
        all_predictions
    )


def main():

    logger.info(
        "Application started"
    )

    # Dataset
    train_loader, test_loader = (
        load_dataset()
    )

    # Train
    history = train(
        train_loader,
        test_loader,
        target_epochs=50
    )

    # Load Trained Model

    model = load_trained_model()
    all_predictions = get_predictions(model, test_loader)

    # Evaluate
    evaluate(
        model,
        test_loader
    )

    # Convert Loader For Visualizations

    X_test, y_test = (
        loader_to_arrays(
            test_loader
        )
    )

    # Predictions

    logger.info(
        "Generating predictions"
    )

    y_pred = get_predictions(
        model,
        test_loader
    )

    # Single Image Prediction

    image = load_external_image(
        "inputs/sample_image.jpg"
    )

    (
        predicted_class,
        confidence,
        probabilities
    ) = predict_single_image(
        model,
        image
    )

    # Visualizations

    show_dataset_samples(
        X_test,
        y_test
    )

    show_correct_predictions(
        X_test,
        y_test,
        y_pred
    )

    show_misclassifications(
        X_test,
        y_test,
        y_pred
    )

    # Training Curves

    history_file = Path(
        "outputs/history.pkl"
    )

    if history_file.exists():

        with open(
            history_file,
            "rb"
        ) as f:

            history = pickle.load(
                f
            )

        plot_training_history(
            history
        )

        plot_accuracy_loss(
            history
        )

  # Error Analysis

    show_errors(
        test_loader
    )

    logger.info(
        "Application finished"
    )


if __name__ == "__main__":
    main()
=======
    plot_accuracy_loss,
)
from src.error import show_errors
import numpy as np
from src.logger import get_logger
import pickle
from pathlib import Path

logger = get_logger(__name__)

logger.info("Application started")


# Load Dataset

X_train, X_test, y_train, y_test = load_dataset()

#Train Model
history = train(
    X_train,
    y_train,
    target_epochs=20
)

# Evaluate Model

evaluate(
    X_test,
    y_test
)

# Load Model

model = load_trained_model()

# Predict Entire Test Set

predictions = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(
    predictions,
    axis=1
)

# Single Image Prediction Example

image = load_external_image(
    "inputs/sample_image.jpg"
)

predicted_class, confidence, probabilities = predict_single_image(
    model,
    image
    # X_test[0]
)

# Visualizations

show_dataset_samples(
    X_test,
    y_test
)

show_correct_predictions(
    X_test,
    y_test,
    y_pred
)

show_misclassifications(
    X_test,
    y_test,
    y_pred
)

with open(
    "outputs/history.pkl",
    "rb"
) as f:
    history = pickle.load(f)


plot_training_history(
    history
)

plot_accuracy_loss(
    history
)

# Error Analysis

show_errors(
    X_test,
    y_test
)

logger.info("Application finished")
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
