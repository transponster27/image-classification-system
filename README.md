# Open-Set Image Classification System using PyTorch ResNet18

## Overview

This project is an end-to-end deep learning image classification system built using PyTorch and ResNet18. The model performs classification on the ten CIFAR-10 categories while also detecting previously unseen images through an additional "Unknown" class.

The project demonstrates the complete machine learning lifecycle, including data preprocessing, augmentation, model training, checkpointing, evaluation, error analysis, visualization, API deployment, and cloud hosting. The final solution is deployed using FastAPI, Gradio, and Hugging Face Spaces.

---

## Problem Statement

Traditional image classifiers assume every input belongs to one of the classes seen during training. In real-world applications, models frequently encounter images that do not belong to any known category.

This project addresses that challenge through Open-Set Recognition by:

- Classifying images into CIFAR-10 categories
- Detecting unseen objects as an Unknown class
- Providing confidence scores and probability distributions
- Supporting production-style deployment and inference

---

## Dataset

### Known Classes

The model is trained on CIFAR-10, which contains:

- 50,000 training images
- 10,000 test images
- 10 object categories

Classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

### Unknown Class

To simulate unseen objects, images were sampled from CIFAR-100.

Dataset composition:

- 50,000 CIFAR-10 training images
- 5,000 CIFAR-100 images labeled as Unknown
- 10,000 CIFAR-10 test images
- 1,000 CIFAR-100 images labeled as Unknown

Final dataset:

- 55,000 training samples
- 11,000 test samples
- 11 classes total

---

## Features

### Deep Learning Pipeline

- Custom ResNet18 implementation in PyTorch
- Open-set image classification
- Unknown class detection
- Probability-based prediction
- Confidence score estimation

### Training Features

- Data augmentation
- Random cropping
- Horizontal flipping
- Color jittering
- Label smoothing
- Weight decay regularization
- Learning rate scheduling
- Early stopping
- Checkpoint recovery

### Evaluation Features

- Classification report
- Confusion matrix
- Error analysis
- Training history visualization
- Misclassification inspection
- Correct prediction visualization

### Deployment Features

- FastAPI inference API
- Gradio frontend
- Hugging Face Spaces deployment
- Image upload support
- Top-3 prediction display

---

## Project Structure

```text
project/

├── app.py
├── api.py
├── main.py
├── requirements.txt
│
├── src/
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── visualisation.py
│   ├── error.py
│   ├── unknown.py
│   └── logger.py
│
├── models/
│   └── resnet_cifar10.pth
│
├── outputs/
│   ├── reports/
│   ├── plots/
│   └── predictions/
│
└── data/
```

---

## Model Architecture

The classifier uses a custom ResNet18 architecture consisting of:

- Residual blocks
- Batch normalization
- ReLU activations
- Skip connections
- Global average pooling
- Fully connected classification head

Output classes:

- 10 CIFAR-10 classes
- 1 Unknown class

Total output classes: 11

---

## Training Configuration

### Optimizer

Adam

### Loss Function

Cross Entropy Loss with Label Smoothing

```python
nn.CrossEntropyLoss(label_smoothing=0.1)
```

### Learning Rate

```python
1e-4
```

### Regularization

```python
weight_decay = 1e-4
```

### Scheduler

```python
ReduceLROnPlateau
```

### Early Stopping

Patience:

```python
5 epochs
```

---

## Results

### Classification Performance

Overall test accuracy:

```text
88%
```

Macro F1 Score:

```text
88%
```

Weighted F1 Score:

```text
88%
```

Correct predictions:

```text
Approximately 9,680
```

Misclassifications:

```text
Approximately 1,320
```

---

## Class-wise Performance

### Strongest Classes

- Automobile
- Ship
- Horse
- Truck
- Airplane

These classes achieved precision and recall values above 90%.

### Most Challenging Classes

- Cat
- Dog
- Bird

Performance was lower due to visual similarity and higher intra-class variation.

### Unknown Detection

Unknown class metrics:

```text
Precision: 67%
Recall: 67%
F1 Score: 67%
```

The model successfully identified approximately 670 previously unseen images.

---

## Challenges Encountered

### Overfitting

Problem:

Training accuracy exceeded validation accuracy significantly.

Solution:

- Data augmentation
- Weight decay
- Label smoothing
- Learning rate scheduling
- Early stopping

---

### CUDA Memory Errors

Problem:

GPU memory exhaustion during evaluation and visualization.

Solution:

- Batch-wise inference
- Proper tensor cleanup
- Efficient checkpoint loading

---

### DataLoader Failures on Windows

Problem:

Multiprocessing worker crashes and shared memory errors.

Solution:

```python
num_workers=0
```

---

### Tensor Shape Mismatches

Problem:

Visualization and inference errors caused by inconsistent tensor formats.

Solution:

Careful conversion between:

```text
NCHW
```

and

```text
NHWC
```

formats.

---

### Checkpoint Recovery

Problem:

Training could not resume correctly after interruptions.

Solution:

Full checkpoint saving and restoration including:

- Model state
- Optimizer state
- Scheduler state
- Epoch number
- Best validation loss

---

## API Usage

### Start FastAPI

```bash
uvicorn api:app --reload
```

### Health Endpoint

```http
GET /health
```

### Prediction Endpoint

```http
POST /predict
```

Supported formats:

- JPG
- JPEG
- PNG
- BMP
- WEBP

---

## Gradio Application

Run locally:

```bash
python app.py
```

Features:

- Image upload
- Top-3 predictions
- Confidence scores
- Unknown detection

---

## Deployment

The application is deployed using:

- Hugging Face Spaces
- Gradio
- PyTorch

Deployment supports real-time image classification directly through the browser.

---

## Technologies Used

### Machine Learning

- PyTorch
- Torchvision
- NumPy
- Scikit-learn

### Visualization

- Matplotlib

### Backend

- FastAPI
- Uvicorn

### Frontend

- Gradio

### Deployment

- Hugging Face Spaces

---

## Future Improvements

Potential enhancements include:

- Confidence calibration
- OpenMax-based unknown detection
- Monte Carlo Dropout uncertainty estimation
- Vision Transformers
- ONNX model optimization
- Docker containerization
- CI/CD deployment pipelines
- Explainable AI using Grad-CAM

---

## Key Learning Outcomes

This project provided hands-on experience with:

- Deep learning model development
- Open-set recognition
- PyTorch training workflows
- Model checkpointing
- Error analysis
- API development
- Interactive ML applications
- Cloud deployment
- Production-oriented machine learning practices

---

## Author

Vardah Rehman

Machine Learning Engineer

Dublin, Ireland