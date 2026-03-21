# Scientific Image Forgery Detection

A deep learning project for detecting forged or manipulated scientific images using ensemble CNN models.

## Overview

This project implements an ensemble of CNN-based classifiers to identify whether scientific images are authentic or have been manipulated. The approach combines multiple model architectures (EfficientNet, ResNet) trained on image data with data augmentation techniques.

## Project Structure

```
ScientificImageForgery/
├── notebooks/
│   ├── 01_research_and_data_collection.ipynb  # Research and external data sources
│   ├── 02_exploratory_data_analysis.ipynb      # Data exploration and visualization
│   ├── 03_data_preparation.ipynb               # Data preprocessing and augmentation
│   ├── 04_model_training.ipynb                 # Model training pipeline
│   └── 05_model_submission.ipynb               # Inference and submission generation
├── requirements.txt                            # Python dependencies
└── README.md
```

## Notebooks

1. **Research and Data Collection** - Literature review of forgery detection methods and identification of external datasets
2. **Exploratory Data Analysis** - Understanding data characteristics, distribution, and patterns
3. **Data Preparation** - Preprocessing, augmentation, and dataset creation
4. **Model Training** - Training ensemble of EfficientNet/ResNet models
5. **Model Submission** - Loading trained models and generating predictions

## Methods

### Deep Learning Approaches
- CNN-based classifiers (EfficientNet, ResNet)
- Vision Transformers for feature extraction
- Ensemble methods combining multiple architectures

### Traditional Methods (Researched)
- Block-based detection (DCT, DWT)
- Keypoint-based detection (SIFT, SURF)
- Error Level Analysis (ELA)
- Noise and frequency analysis

## Setup

```bash
pip install -r requirements.txt
```

### Dependencies
- numpy, pandas, matplotlib, seaborn
- torch, torchvision
- Pillow, opencv-python
- scikit-learn, albumentations
- tqdm, kaggle

## Usage

1. Run notebooks in order from `01` through `05`
2. Training outputs models to the `output` directory
3. Final notebook generates submission file

## Requirements

- Python 3.8+
- CUDA-capable GPU recommended for training
