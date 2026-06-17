CIFAR-10 Classification System with ResNet18, Unknown Detection, and API Deployment

#  ProjectOverview

This project is an end-to-end deep learning pipeline for image classification using CIFAR-10, extended with CIFAR-100-based unknown class detection. It includes training, evaluation, interpretability visualizations, model persistence, and a FastAPI inference service.

The system evolves from a baseline CNN to a ResNet18 architecture and incorporates uncertainty estimation (entropy-based unknown detection) to handle out-of-distribution inputs.

#  ProblemStatement

Standard image classifiers assume all test inputs belong to known training classes. In real-world scenarios, this assumption breaks due to out-of-distribution (OOD) inputs. This project addresses:

Multi-class image classification (CIFAR-10)
Handling unknown/unseen classes using CIFAR-100 samples
Reducing misclassification and overconfidence
Improving robustness using ResNet18 and regularization techniques

#  Dataset

CIFAR-10: 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
CIFAR-100: Used to simulate unknown class samples

Unknown class construction:

Random subset of CIFAR-100 images
Assigned label: 10 ("unknown")
Combined with CIFAR-10 for training and evaluation

Final label space:

10 CIFAR-10 classes + 1 unknown class = 11 total classes

#  Architecture
CNN Baseline (initial experiments)
Conv2D + MaxPooling
Dense layers
Dropout regularization
Final Model: ResNet18 (custom implementation)

Key components:

Residual blocks with skip connections
Batch Normalization
Global Average Pooling
Softmax classification head

Why ResNet:

Prevents vanishing gradients
Enables deeper feature extraction
Improves convergence stability compared to plain CNNs

#  TrainingPipeline

The training system includes:

Model checkpointing
Early stopping
Learning rate scheduling (ReduceLROnPlateau)
Resume training from last epoch
Persistent training history logging

Optimization:

Adam optimizer
Sparse categorical crossentropy loss
Batch size: 256
Epochs: configurable (20–50 typical)

#  UnknownClassDetection

Instead of a separate model, unknown detection is handled using:

Softmax probability distribution
Entropy-based uncertainty scoring
Confidence thresholding

Logic:

If max probability < threshold OR entropy > threshold → classify as "unknown"

This improves real-world robustness for unseen inputs.

# EvaluationMetrics

The system uses:

Precision
Recall
F1-score
Confusion matrix
Class-wise accuracy

Insights:

Known classes achieve significantly higher accuracy than unknown class
Misclassification often occurs between visually similar classes (cat/dog, bird/deer)

# Visualizations

Generated outputs include:

Dataset sample grid
Correct vs incorrect predictions
Misclassification analysis
Training vs validation accuracy curves
Loss curves
Confusion matrix heatmap

These help diagnose:

Overfitting
Underfitting
Class imbalance behavior
Model convergence stability

# APIDeployment

FastAPI-based inference service includes:

Endpoints:

GET / → Health check
GET /health → Model status
POST /predict → Image classification

Features:

Upload image inference
Temporary file handling
Top-k prediction probabilities
JSON response format

# TechStack

Python
Pytorch
NumPy
Scikit-learn
Matplotlib
FastAPI
Pillow
Pickle (for history tracking)

# ProjectStructure

project/
│
├── src/
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── visualisation.py
│   ├── error.py
│   ├── logger.py
│
├── models/
│   ├── resnet_cifar10.keras
│
├── outputs/
│   ├── history.pkl
│   ├── reports/
│   ├── plots/
│
├── inputs/
│   ├── sample_image.jpg
│
├── main.py
├── api.py
├── requirements.txt

# KeyResults
Final accuracy: ~65–75% (depending on unknown thresholding strategy)
Unknown detection improves real-world robustness but reduces overall accuracy slightly
ResNet18 significantly outperforms baseline CNN in convergence stability

# KnownLimitations
CIFAR-10 resolution (32x32) limits feature richness
Unknown class is artificially constructed (not true OOD distribution)
Softmax-based uncertainty is not perfect for OOD detection
CPU training significantly slower than GPU

# FutureImprovements
Replace softmax OOD detection with:
Temperature scaling
MC Dropout
Energy-based models
Fine-tune pretrained ResNet50
Add HuggingFace + Gradio deployment
Convert pipeline into Dockerized microservice
Add real-time webcam inference

# HowToRun
pip install -r requirements.txt

python main.py

For API:

uvicorn api:app --reload

# AuthorNotes

This project demonstrates full-stack ML engineering:

Data engineering
Model design
Training orchestration
Evaluation pipeline
Deployment via API
Uncertainty modeling