# Chest X-Ray Abnormality Detection

An automated system for detecting abnormalities in chest X-ray images using deep learning and computer vision techniques.

## Project Overview

This project implements a deep learning-based system to classify chest X-rays as "normal" or "abnormal" using convolutional neural networks. The system leverages transfer learning with pre-trained models to achieve high accuracy with limited training data.

### Key Features

- **Data preprocessing pipeline** for chest X-ray images
- **Transfer learning** with pre-trained models (ResNet50, MobileNetV2, VGG16)
- **Model fine-tuning** for improved performance
- **Comprehensive evaluation metrics** for model assessment
- **Visualization of model decisions** using Grad-CAM for explainability
- **Interactive web interface** for uploading and analyzing X-ray images

## Dataset

The project supports multiple chest X-ray datasets:

1. **NIH ChestX-ray14 dataset** - Contains 112,120 X-ray images from 30,805 unique patients with 14 disease labels
   - Source: [NIH ChestX-ray Dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)

2. **COVIDx dataset** - Includes normal, pneumonia, and COVID-19 cases
   - Source: [COVIDx Dataset](https://github.com/lindawangg/COVID-Net/blob/master/docs/COVIDx.md)

3. **Synthetic sample dataset** - Automatically generated for testing when real data is unavailable

## Model Architecture

The project uses transfer learning with pre-trained models:

- **Base models**: ResNet50, MobileNetV2, or VGG16 (configurable)
- **Custom top layers**: Global average pooling, dense layers with dropout for regularization
- **Training strategy**: Two-phase approach with initial training and fine-tuning
- **Input handling**: Grayscale X-ray images are converted to 3-channel format for compatibility with pre-trained models

## Performance Metrics

The model evaluation includes comprehensive metrics:

- Accuracy
- Precision & Recall
- F1-Score
- ROC/AUC
- Confusion Matrix

## Setup Instructions

### Prerequisites

- Python 3.8+ 
- pip package manager

### Installation

1. Clone this repository
   ```bash
   git clone https://github.com/vigneshrv10/chest-xray-abnormality-detection.git
   cd chest-xray-abnormality-detection
   pip install -r requirements.txt
   ```
3. Download the dataset (see Data section)
4. Run the training script: `python src/models/train_model.py`
5. Launch the web app: `streamlit run src/web_app/app.py`

## Data

This project uses the [NIH ChestX-ray14 dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC), which contains 112,120 X-ray images from 30,805 unique patients with 14 disease labels.

Alternatively, you can use the [COVIDx dataset](https://github.com/lindawangg/COVID-Net/blob/master/docs/COVIDx.md) which includes normal, pneumonia, and COVID-19 cases.

## Model Architecture

The project uses transfer learning with a pre-trained ResNet50 model, fine-tuned for binary classification of chest X-rays.

## Performance Metrics

- Accuracy
- Precision & Recall
- F1-Score
- ROC/AUC

## Web Application

The Streamlit web application allows users to upload X-ray images and receive predictions with visualization of the areas that influenced the model's decision.