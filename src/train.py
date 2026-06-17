from pathlib import Path
<<<<<<< HEAD
import json
import pickle

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
=======
import pickle
import json

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

from src.logger import get_logger
from src.model import build_model

logger = get_logger(__name__)


def train(
<<<<<<< HEAD
    train_loader,
    val_loader,
    target_epochs=50
=======
        X_train,
        y_train,
        target_epochs=20
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
):

    logger.info("Training pipeline started")

<<<<<<< HEAD

    # Directories

=======
    # Ensure directories exist
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/reports").mkdir(parents=True, exist_ok=True)

<<<<<<< HEAD
    model_path = Path("models/resnet_cifar10.pth")
    best_model_path = Path("models/best_resnet_cifar10.pth")
    history_file = Path("outputs/history.pkl")


    # Device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")


    # Model

    model = build_model().to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    optimizer = Adam(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    # Resume Training

    start_epoch = 0

    if model_path.exists():

        logger.info(
            "Loading checkpoint"
        )

        checkpoint = torch.load(
            model_path,
            map_location=device
        )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler"]
        )

        start_epoch = checkpoint[
            "epoch"
        ]

        logger.info(
            f"Resuming from epoch {start_epoch}"
        )


    # Loss + Optimizer

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = Adam(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )


    # History

    if history_file.exists():
        with open(history_file, "rb") as f:
            history = pickle.load(f)
    else:
        history = {
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": []
        }


    # Early stopping

    best_val_loss = float("inf")
    patience = 5
    early_counter = 0


    # Training loop

    for epoch in range(start_epoch, target_epochs):

        logger.info(f"Epoch {epoch+1}/{target_epochs}")

        #  TRAIN 
        model.train()

        train_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = correct / total

        #  VALIDATION 
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        scheduler.step(val_loss)

        logger.info(
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
        )
        logger.info(
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        #  HISTORY 
        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        #  SAVE LAST MODEL 
        torch.save(
        {
            "epoch": epoch + 1,

            "model":
            model.state_dict(),

            "optimizer":
            optimizer.state_dict(),

            "scheduler":
            scheduler.state_dict(),

            "best_val_loss":
            best_val_loss
        },
        model_path
    )

        #  SAVE BEST MODEL 
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            early_counter = 0

            torch.save(
                model.state_dict(),
                best_model_path
            )

            logger.info(
                "New best model saved"
            )

        else:

            early_counter += 1

        #  SAVE STATE 
    

        with open(history_file, "wb") as f:
            pickle.dump(history, f)

        #  EARLY STOPPING 
        if early_counter >= patience:
            logger.info("Early stopping triggered")
            break

    logger.info("Training completed")
=======
    # Load last epoch state
    epoch_file = Path("outputs/last_epoch.json")
    initial_epoch = 0

    if epoch_file.exists():
        with open(epoch_file, "r") as f:
            initial_epoch = json.load(f)["last_epoch"]

        logger.info(f"Resuming from epoch {initial_epoch}")
    else:
        logger.info("Starting from scratch")

    # Load or create model
    model_path = Path("models/resnet_cifar10.keras")

    if model_path.exists():
        logger.info("Existing model found. Loading...")
        model = load_model(model_path)
    else:
        logger.info("No model found. Creating new one...")
        model = build_model()

    # Compile model
    optimizer = Adam(learning_rate=1e-4)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    logger.info("Model compiled")

    # Callbacks
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        filepath="models/resnet_cifar10.keras",
        save_freq="epoch",
        save_best_only=False
    )

    # Skip if already trained
    if initial_epoch >= target_epochs:
        logger.info(
            f"Already trained ({initial_epoch}/{target_epochs})"
        )
        return None

    # TRAIN MODEL
    logger.info("Training started")

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        initial_epoch=initial_epoch,
        epochs=target_epochs,
        batch_size=256,
        callbacks=[early_stop, reduce_lr, checkpoint],
        verbose=1
    )

    # SAVE MODEL
    model.save(model_path)
    logger.info("Model saved")

    # SAVE HISTORY (APPEND SAFE)
    history_file = Path("outputs/history.pkl")

    if history_file.exists():
        with open(history_file, "rb") as f:
            old_history = pickle.load(f)
    else:
        old_history = {}

    for key, values in history.history.items():
        if key not in old_history:
            old_history[key] = []
        old_history[key].extend(values)

    with open(history_file, "wb") as f:
        pickle.dump(old_history, f)

    logger.info("History saved")

    # SAVE MODEL SUMMARY
    with open("outputs/reports/model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda x: f.write(x + "\n"))

    logger.info("Model summary saved")

    # UPDATE EPOCH TRACKER
    completed_epoch = initial_epoch + len(history.history["loss"])

    with open(epoch_file, "w") as f:
        json.dump(
            {"last_epoch": completed_epoch},
            f
        )

    logger.info(f"Training completed up to epoch {completed_epoch}")

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    return history