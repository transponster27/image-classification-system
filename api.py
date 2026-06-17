from pathlib import Path
import tempfile
<<<<<<< HEAD
import os

import numpy as np

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

import torch

=======

from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException
import numpy as np

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
from src.logger import get_logger

from src.predict import (
    load_trained_model,
    load_external_image,
    predict_single_image,
    CLASS_NAMES
)

logger = get_logger(__name__)

<<<<<<< HEAD

# Device


DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# FastAPI App


app = FastAPI(
    title="CIFAR10 + Unknown Classifier API",
    description="PyTorch ResNet18 Image Classification API",
    version="2.0.0"
)


# Load Model Once

=======
# FastAPI Application

app = FastAPI(
    title="CIFAR-10 Image Classification API",
    description="CNN-based image classification using TensorFlow/Keras",
    version="1.0.0"
)

# Load model once when API starts
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

logger.info(
    "Loading trained model..."
)

model = load_trained_model()

logger.info(
<<<<<<< HEAD
    f"Model loaded on {DEVICE}"
)


# Root Endpoint


@app.get("/")
def home():

    return {
        "message":
        "CIFAR10 ResNet18 API Running",

        "classes":
        CLASS_NAMES
    }



# Health Endpoint


@app.get("/health")
def health():

    return {

        "status":
        "healthy",

        "model_loaded":
        True,

        "device":
        DEVICE
    }



# Prediction Endpoint


=======
    "API ready"
)

# Root Endpoint

@app.get("/")
def home():
    """
    API landing page.
    """

    return {
        "message":
        "CIFAR-10 Image Classification API Running"
    }


# Health Check

@app.get("/health")
def health():
    """
    Used by monitoring systems
    to verify API availability.
    """

    return {
        "status": "healthy",
        "model_loaded": True
    }


# Prediction Endpoint

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
@app.post("/predict")
async def predict(
        file: UploadFile = File(...)
):
<<<<<<< HEAD

    temp_path = None
=======
    """
    Upload image and return prediction.
    """
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

    try:

        logger.info(
            f"Received file: {file.filename}"
        )

<<<<<<< HEAD
#         # Validate extension
# 
        allowed_extensions = [
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp"
        ]

        suffix = Path(
            file.filename
        ).suffix.lower()

        if suffix not in allowed_extensions:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported file type. "
                    "Upload jpg, jpeg, png, bmp, or webp."
                )
            )

#         # Save uploaded file
# 
=======
        # Save uploaded image temporarily

        suffix = Path(
            file.filename
        ).suffix

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            contents = await file.read()

            temp_file.write(
                contents
            )

            temp_path = temp_file.name

<<<<<<< HEAD
#         # Preprocess image
# 
=======
        # Preprocess image

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        image = load_external_image(
            temp_path
        )

<<<<<<< HEAD
#         # Predict
# 
        (
            predicted_class,
            confidence,
            probabilities
        ) = predict_single_image(
            model,
            image
        )

#         # Top 3 Predictions
# 
=======
        # Predict

        predicted_class, confidence, probabilities = (
            predict_single_image(
                model,
                image
            )
        )

        # Top 3 predictions

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        top_predictions = []

        top3 = np.argsort(
            probabilities[0]
        )[-3:][::-1]

        for idx in top3:

            top_predictions.append({

                "class":
<<<<<<< HEAD
                CLASS_NAMES[int(idx)],
=======
                CLASS_NAMES[idx],
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

                "probability":
                round(
                    float(
                        probabilities[0][idx]
                    ),
                    4
                )
            })

        logger.info(
            f"Prediction={predicted_class}"
        )

<<<<<<< HEAD
=======
        # API Response

>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
        return {

            "filename":
            file.filename,

            "prediction":
            predicted_class,

            "confidence":
            round(
                confidence,
                4
            ),

            "top_predictions":
            top_predictions
        }

<<<<<<< HEAD
    except HTTPException:

        raise

=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f
    except Exception as e:

        logger.exception(
            "Prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

<<<<<<< HEAD
    finally:

        # Cleanup temp file

        if (
            temp_path
            and
            os.path.exists(temp_path)
        ):

            os.remove(
                temp_path
            )


=======
>>>>>>> f6f5f2d59c1510ba90544ba7d1a2d4cc3c14dd9f

# Run

# uvicorn api:app --reload