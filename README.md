# Facial Expression Recognition Using CNN

A deep learning-based facial expression classification system built using **Convolutional Neural Networks (CNNs)** and the **FER-2013 dataset**. The project classifies facial images into seven expression categories and provides an interactive web application using Streamlit.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras" alt="Keras"/>
  <img src="https://img.shields.io/badge/OpenCV-Face%20Detection-green?logo=opencv" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Dataset-FER--2013-purple" alt="FER-2013"/>
</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Features](#3-features)
4. [Expression Categories](#4-expression-categories)
5. [Dataset Description](#5-dataset-description)
6. [Complete Project Workflow](#6-complete-project-workflow)
7. [Data Preprocessing](#7-data-preprocessing)
8. [Model Development Journey](#8-model-development-journey)
9. [Final V4 CNN Architecture](#9-final-v4-cnn-architecture)
10. [Training Configuration](#10-training-configuration)
11. [Performance Evaluation](#11-performance-evaluation)
12. [Class-wise Results and Analysis](#12-class-wise-results-and-analysis)
13. [Important Improvements](#13-important-improvements)
14. [Application Architecture](#14-application-architecture)
15. [Project Structure](#15-project-structure)
16. [Technologies Used](#16-technologies-used)
17. [Installation and Setup](#17-installation-and-setup)
18. [Running the Application](#18-running-the-application)
19. [Important Technical Details](#19-important-technical-details)
20. [Limitations](#20-limitations)
21. [Future Enhancements](#21-future-enhancements)
22. [References](#22-references)

---

## 1. Project Overview

Facial Expression Recognition (FER) is a computer vision task that identifies visible facial expression patterns from images.

This project implements a **seven-class facial expression recognition system** using a CNN trained on the FER-2013 dataset.

The final model accepts grayscale facial images of size **48 × 48 pixels** and predicts one of seven expression categories.

The project follows an end-to-end machine learning workflow:

- Dataset preparation and exploration.
- Image preprocessing and normalization.
- CNN architecture development.
- Handling class imbalance.
- Data augmentation and model regularization.
- Model training and fine-tuning.
- Performance evaluation using multiple metrics.
- Integration of the trained model into a Streamlit application.

The final trained model is saved in Keras format and integrated with OpenCV-based face detection.

## 2. Objectives

- Develop a CNN-based facial expression classification model.
- Understand and implement the complete deep learning pipeline.
- Analyze the effect of class imbalance on classification performance.
- Experiment with different CNN architectures.
- Improve classification performance through architectural and training changes.
- Evaluate the model using accuracy, precision, recall, F1-score and balanced accuracy.
- Develop an interactive application for image-based predictions.

## 3. Features

- Seven-category facial expression classification.
- Face detection using OpenCV Haar Cascade.
- Automatic face cropping and preprocessing.
- Grayscale conversion and 48 × 48 image resizing.
- Pixel normalization.
- CNN-based feature extraction and classification.
- Training-time data augmentation.
- Square-root-based class sampling.
- Model evaluation and confusion matrix analysis.
- Interactive Streamlit interface.
- Class-wise prediction scores.

## 4. Expression Categories

The model predicts the following seven categories:

| Class Index | Expression |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

**Important:** The class order must remain consistent between model training, evaluation and application inference.

## 5. Dataset Description

### FER-2013

The project uses the FER-2013 facial expression recognition dataset.

Dataset characteristics:

| Property | Value |
|---|---:|
| Dataset | FER-2013 |
| Total images | 35,887 |
| Image dimensions | 48 × 48 |
| Image channels | 1 (Grayscale) |
| Number of classes | 7 |
| Training set | 28,709 |
| Test set | 7,178 |
| Training subset used for model fitting | 22,968 |
| Validation subset | 5,741 |

The original training partition was divided into training and validation subsets using an **80:20 split with random seed 42**.

### Dataset Split

| Subset | Images | Percentage of Original Training Partition |
|---|---:|---:|
| Training | 22,968 | 80% |
| Validation | 5,741 | 20% |
| Test | 7,178 | Separate original test partition |
| **Total** | **35,887** | |

### Training Class Distribution

| Expression | Images |
|---|---:|
| Angry | 3,995 |
| Disgust | 436 |
| Fear | 4,097 |
| Happy | 7,215 |
| Neutral | 4,965 |
| Sad | 4,830 |
| Surprise | 3,171 |
| **Total** | **28,709** |

### Test Class Distribution

| Expression | Images |
|---|---:|
| Angry | 958 |
| Disgust | 111 |
| Fear | 1,024 |
| Happy | 1,774 |
| Neutral | 1,233 |
| Sad | 1,247 |
| Surprise | 831 |
| **Total** | **7,178** |

### Dataset Imbalance

The dataset has an imbalanced class distribution.

For example:
- Happy contains 7,215 training images.
- Disgust contains only 436 training images.

This difference can cause a model to favor frequently occurring categories and perform poorly on under-represented categories.

To address this issue, square-root-based sampling was explored during model development.

**Dataset source:** [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

## 6. Complete Project Workflow

```text
                  FER-2013 DATASET
                         |
                         v
                DATASET EXPLORATION
                         |
                         v
                 DATA PREPROCESSING
                         |
              -----------------------
              |          |          |
           Grayscale   Resize    Normalize
                      48 x 48     /255
              -----------------------
                         |
                         v
                TRAIN / VALIDATION
                    PARTITION
                         |
                         v
              CLASS IMBALANCE HANDLING
                 Square-root Sampling
                         |
                         v
                 CNN ARCHITECTURE
                    DEVELOPMENT
                         |
                         v
                 MODEL TRAINING
                         |
                         v
              VALIDATION-BASED SELECTION
                         |
                         v
                 FINAL V4 MODEL
                         |
                         v
                 TEST EVALUATION
                         |
                         v
                 MODEL SAVING
                         |
                         v
                STREAMLIT APPLICATION
                         |
                         v
                  IMAGE UPLOAD
                         |
                         v
                OPENCV FACE DETECTION
                         |
                         v
                 FACE PREPROCESSING
                         |
                         v
                  CNN PREDICTION
                         |
                         v
               PREDICTED EXPRESSION
                  + CLASS SCORES
```

## 7. Data Preprocessing

Preprocessing ensures that all input images have a consistent format before being passed to the CNN.

### 7.1 Image Resizing

All images are resized to:

```text
Height: 48 pixels
Width:  48 pixels
Channels: 1
```

Final input shape:

```python
(48, 48, 1)
```

### 7.2 Grayscale Conversion

The dataset images are processed as grayscale images, reducing the input dimensionality and focusing the model on facial structure and expression patterns.

### 7.3 Pixel Normalization

Pixel values originally range from 0 to 255.

They are normalized to the range [0, 1]:

```python
image = image.astype("float32") / 255.0
```

### 7.4 Training and Validation Split

The original training partition is divided into:

- 80% training data.
- 20% validation data.

A fixed random seed of 42 is used for reproducibility.

### 7.5 Data Augmentation

The final V4 model uses training-time augmentation:

- Random horizontal flipping.
- Random rotation.
- Random translation.
- Random zoom.
- Random contrast adjustment.

These transformations help the model learn more robust features and reduce over-reliance on specific image patterns.

## 8. Model Development Journey

Multiple experiments were conducted to understand the impact of architecture and training strategies.

The development progressed from an initial CNN to a compact CNN and finally to a larger V4 architecture.

### Experiment 1: Initial CNN

The first model used a relatively large CNN architecture.

| Parameter | Result |
|---|---:|
| Total parameters | 878,631 |
| Best validation accuracy | 36.09% |
| Test accuracy | 36.26% |

**Observations:**

- The initial architecture did not learn sufficiently discriminative features.
- Classification performance was low.
- The results motivated architectural and training improvements.

### Experiment 2: Compact CNN

A smaller CNN architecture was developed to explore a more efficient feature extraction and classification structure.

Major changes:

- Compact convolutional architecture.
- Batch normalization.
- Dropout regularization.
- Global Average Pooling.
- Square-root-based class sampling.

Training configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.0003 |
| Loss function | Sparse Categorical Cross-Entropy |
| Maximum epochs | 40 |
| Batch size | 64 |
| Learning-rate scheduler | ReduceLROnPlateau |
| Early stopping | Enabled |

Results:

| Metric | Result |
|---|---:|
| Total parameters | 110,759 |
| Best validation accuracy | 45.55% |
| Test accuracy | 46.95% |

### Experiment 3: Fine-Tuning the Compact CNN

The compact model was further fine-tuned using its own saved checkpoint.

Changes explored:

- Fine-tuning from the project's own trained weights.
- Normalized square-root-based class weighting.
- Cosine learning-rate decay.
- Label smoothing.
- Early stopping.
- Best-model checkpoint saving.

Training configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.0001 |
| Learning-rate schedule | Cosine Decay |
| Loss function | Categorical Cross-Entropy |
| Label smoothing | 0.05 |
| Maximum fine-tuning epochs | 12 |
| Best checkpoint epoch | 8 |

Results:

| Metric | Result |
|---|---:|
| Best validation accuracy | 46.44% |
| Test accuracy | 47.35% |

### Experiment 4: Final V4 CNN

The final V4 model introduced a deeper and wider CNN architecture.

Major changes:

- Four convolutional blocks.
- Two convolution layers per block.
- Increased feature extraction capacity.
- Batch normalization and ReLU activation.
- Max pooling and dropout.
- Dense classification head.
- Training-time data augmentation.
- Square-root-based class sampling.
- Validation Macro F1-based model selection.

Final model details:

| Parameter | Value |
|---|---:|
| Architecture | V4 CNN |
| Total parameters | 5,874,631 |
| Input shape | 48 × 48 × 1 |
| Output classes | 7 |
| Initial learning rate | 0.0003 |
| Optimizer | Adam |
| Best checkpoint epoch | 68 |
| Model selection metric | Validation Macro F1 |
| Final model file | `fer_v4_final.keras` |

The V4 model achieved the strongest validation and test results among the reported experiments.

## 9. Final V4 CNN Architecture

The final model contains four convolutional feature-extraction blocks followed by a fully connected classification head.

### Architecture Summary

| Stage | Configuration |
|---|---|
| Input | 48 × 48 × 1 |
| Block 1 | 64 filters, two convolution layers |
| Block 2 | 128 filters, two convolution layers |
| Block 3 | 256 filters, two convolution layers |
| Block 4 | 512 filters, two convolution layers |
| Convolution activation | ReLU |
| Normalization | Batch Normalization |
| Pooling | Max Pooling |
| Block dropout | 0.25 |
| Flatten | Feature vector |
| Dense layer | 256 neurons |
| Dense activation | ReLU |
| Dense dropout | 0.50 |
| Output layer | 7 neurons |
| Output activation | Softmax |

### Architecture Components

**Convolutional Layers**

Extract spatial features such as edges, facial contours, eyes, eyebrows and mouth patterns.

**Batch Normalization**

Normalizes intermediate activations and helps stabilize training.

**ReLU Activation**

Introduces non-linearity into the network.

**Max Pooling**

Reduces spatial dimensions while retaining important features.

**Dropout**

Randomly deactivates neurons during training to help reduce overfitting.

**Flatten**

Converts the final feature maps into a one-dimensional feature vector.

**Dense Layer**

Learns combinations of extracted facial features for classification.

**Softmax Output**

Produces a score for each of the seven expression categories.

### Model Parameters

| Parameter | Value |
|---|---:|
| Total parameters | 5,874,631 |
| Input shape | 48 × 48 × 1 |
| Output neurons | 7 |
| Model format | Keras `.keras` |
| Saved model | `models/fer_v4_final.keras` |
| Approximate model size | 67.37 MB |

## 10. Training Configuration

The final V4 model uses the following training strategies:

| Configuration | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Initial learning rate | 0.0003 |
| Loss function | Categorical classification loss |
| Sampling strategy | Square-root class sampling |
| Class weights | Not used in final V4 |
| Data augmentation | Enabled |
| Early stopping | Enabled |
| Learning-rate adjustment | ReduceLROnPlateau |
| Checkpoint selection | Validation Macro F1 |
| Best checkpoint epoch | 68 |

### Square-Root-Based Sampling

To reduce the influence of class imbalance, sampling probabilities were made proportional to the square root of class frequencies.

Conceptually:

\[
p_i = \frac{\sqrt{n_i}}{\sum_j \sqrt{n_j}}
\]

Where:

- \(p_i\) is the sampling probability of class \(i\).
- \(n_i\) is the number of training examples in class \(i\).

This strategy provides additional representation to minority classes without giving them the same sampling probability as the majority classes.

**Important:** The final V4 model uses square-root sampling without additional class weights.

## 11. Performance Evaluation

The final V4 model was evaluated on the FER-2013 test partition containing 7,178 images.

### Final V4 Test Results

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | **66.86%** |
| Macro Precision | 65.63% |
| Macro Recall | 65.30% |
| Macro F1-score | **65.28%** |
| Weighted Precision | 66.91% |
| Weighted Recall | 66.86% |
| Weighted F1-score | **66.70%** |
| Balanced Accuracy | **65.30%** |

### Validation Results

The model was selected using validation Macro F1.

| Evaluation Metric | Score |
|---|---:|
| Validation Accuracy | 66.35% |
| Validation Macro F1-score | 64.27% |
| Validation Weighted F1-score | 66.25% |
| Validation Balanced Accuracy | 64.81% |

### Understanding the Metrics

**Accuracy**

The proportion of all predictions that are correct.

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}
\]

**Precision**

The proportion of positive predictions that are correct.

\[
Precision = \frac{TP}{TP+FP}
\]

**Recall**

The proportion of actual positive examples correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

**F1-score**

The harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

**Macro F1-score**

Calculates F1 independently for each class and takes the unweighted average. Each expression category contributes equally.

**Weighted F1-score**

Calculates the class-wise F1 scores and averages them using the number of actual examples in each class as weights.

**Balanced Accuracy**

The average recall across all classes.

These additional metrics are important because the FER-2013 dataset has an imbalanced class distribution.

## 12. Class-wise Results and Analysis

### Final V4 Test Classification Report

| Expression | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Angry | 55.72% | 64.61% | 59.84% | 958 |
| Disgust | 68.22% | 65.77% | 66.97% | 111 |
| Fear | 55.06% | 43.55% | 48.64% | 1,024 |
| Happy | 87.91% | 86.47% | 87.18% | 1,774 |
| Neutral | 60.07% | 67.96% | 63.77% | 1,233 |
| Sad | 55.07% | 52.69% | 53.85% | 1,247 |
| Surprise | 77.36% | 76.05% | 76.70% | 831 |

### Key Observations

- **Happy** achieved the highest F1-score at 87.18%.
- **Surprise** achieved an F1-score of 76.70%.
- **Disgust** achieved an F1-score of 66.97%, although its test support was only 111 images.
- **Fear** remained the most challenging category, with an F1-score of 48.64%.
- **Sad** achieved an F1-score of 53.85%.
- Fear and Sad can be visually similar in low-resolution images, making their classification more difficult.

### Experiment Comparison

| Model | Test Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Initial CNN | 36.26% | — | — | — |
| Compact CNN | 46.95% | — | — | — |
| Fine-tuned Compact CNN | 47.35% | — | — | — |
| V3 Square-root Sampling | 59.40% | 54.46% | 58.10% | 56.47% |
| **Final V4 CNN** | **66.86%** | **65.28%** | **66.70%** | **65.30%** |

The dashes indicate metrics not included in the summarized earlier experiment results.

### Improvement from Initial CNN to V4

| Metric | Initial CNN | Final V4 | Improvement |
|---|---:|---:|---:|
| Test Accuracy | 36.26% | 66.86% | +30.60 percentage points |

The V4 model also improved over the historical V3 test results:

| Metric | V3 | V4 | Improvement |
|---|---:|---:|---:|
| Accuracy | 59.40% | 66.86% | +7.46 pp |
| Macro F1 | 54.46% | 65.28% | +10.82 pp |
| Weighted F1 | 58.10% | 66.70% | +8.60 pp |
| Balanced Accuracy | 56.47% | 65.30% | +8.83 pp |

**Evaluation note:** The test partition was used during earlier development experiments. Therefore, the V4 test result should be interpreted as a final reported evaluation, not as a completely untouched independent estimate. The V4 checkpoint itself was selected using validation Macro F1, not test performance. No further tuning should be performed using these test results.

## 13. Important Improvements

The project went through several development stages.

| Development Stage | Main Change | Outcome |
|---|---|---|
| Initial CNN | First CNN implementation | 36.26% test accuracy |
| Compact CNN | Smaller architecture and regularization | 46.95% test accuracy |
| Fine-tuning | Learning-rate and loss adjustments | 47.35% test accuracy |
| V3 | Improved sampling strategy and evaluation | 59.40% historical test accuracy |
| V4 | Deeper architecture, augmentation and validation Macro F1 selection | 66.86% test accuracy |

### Most Important Technical Improvements

1. **Architecture improvement:** Increased feature extraction capacity through four convolutional blocks.
2. **Data augmentation:** Introduced transformations to improve generalization.
3. **Class imbalance handling:** Used square-root-based sampling.
4. **Model selection:** Used validation Macro F1 rather than relying only on accuracy.
5. **Regularization:** Used batch normalization and dropout.
6. **Evaluation:** Added class-wise precision, recall, F1-score and balanced accuracy.
7. **Application integration:** Connected the final saved model to a Streamlit application.

## 14. Application Architecture

The project includes an interactive web application built using Streamlit.

### Application Workflow

```text
             USER UPLOADS IMAGE
                      |
                      v
             IMAGE INPUT VALIDATION
                      |
                      v
             OPENCV HAAR CASCADE
                FACE DETECTION
                      |
                      v
               FACE SELECTION
                      |
                      v
                FACE CROPPING
                      |
                      v
             GRAYSCALE CONVERSION
                      |
                      v
                RESIZE 48x48
                      |
                      v
              NORMALIZE PIXELS
                      |
                      v
               CNN MODEL INPUT
                      |
                      v
              SEVEN CLASS SCORES
                      |
                      v
              HIGHEST SCORE CLASS
                      |
                      v
              DISPLAY PREDICTION
```

### Application Features

- Upload a facial image.
- Detect a face using OpenCV Haar Cascade.
- Select the largest detected face.
- Crop the detected facial region with padding.
- Resize the face to 48 × 48 pixels.
- Normalize the image.
- Pass the processed image to the V4 CNN.
- Display the predicted expression.
- Display class-wise prediction scores.

### Application Model

```text
models/
    fer_v4_final.keras
```

The Streamlit application loads this model for inference.

**Note:** The scores displayed by the application are Softmax outputs. They should not automatically be interpreted as calibrated probabilities or guaranteed prediction confidence.

## 15. Project Structure

The main repository is organized around the application, saved model, training notebook and project documentation.

```text
Facial_Expression_Recognition/
│
├── models/
│   └── fer_v4_final.keras
│
├── notebooks/
│   └── Facial_Expression_Recognition_V3.ipynb
│
├── app.py
│
├── README.md
│
├── requirements.txt
│
└── Facial_Expression_Recognition_Report_Formatted.pdf
```

The FER-2013 dataset is not required to run the already-trained application. It is required if you want to reproduce training and evaluation.

Training data should be obtained separately from the dataset source.

## 16. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Seaborn | Confusion matrix visualization |
| Scikit-learn | Model evaluation |
| OpenCV | Face detection and image processing |
| Streamlit | Web application |
| Google Colab | Model training environment |

## 17. Installation and Setup

### Prerequisites

- Python installed.
- Git installed.
- Internet connection for dependency installation.
- The repository cloned locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/chaitanyaReddy4/Facial-Expression-Recognition.git
```

Navigate into the project:

```bash
cd Facial-Expression-Recognition
```

### Step 2: Create a Virtual Environment

Windows:

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

Windows Command Prompt:

```bash
.venv\Scripts\activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

If the requirements file is unavailable, the main packages can be installed using:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python streamlit pillow
```

**Note:** TensorFlow and other package versions should be compatible with your Python environment.

### Step 5: Verify the Model File

Make sure the final model exists:

```text
models/fer_v4_final.keras
```

The repository includes the trained model. If it is missing from a downloaded copy, obtain the model from the repository's `models` directory.

## 18. Running the Application

After activating the virtual environment and installing dependencies, execute:

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal, typically:

```text
http://localhost:8501
```

Open that URL in your browser.

### Using the Application

1. Open the Streamlit application.
2. Upload an image containing a visible face.
3. Allow OpenCV to detect the face.
4. View the detected and processed facial region.
5. View the predicted expression.
6. Inspect the class-wise prediction scores.

## 19. Important Technical Details

| Item | Final Value |
|---|---|
| Dataset | FER-2013 |
| Image size | 48 × 48 |
| Image channels | 1 |
| Number of classes | 7 |
| Training images | 22,968 |
| Validation images | 5,741 |
| Test images | 7,178 |
| Training/validation split | 80:20 |
| Random seed | 42 |
| Final architecture | V4 CNN |
| Total model parameters | 5,874,631 |
| Optimizer | Adam |
| Initial learning rate | 0.0003 |
| Sampling strategy | Square-root sampling |
| Data augmentation | Enabled |
| Best checkpoint epoch | 68 |
| Model selection metric | Validation Macro F1 |
| Test accuracy | 66.86% |
| Test Macro F1 | 65.28% |
| Test Weighted F1 | 66.70% |
| Test Balanced Accuracy | 65.30% |
| Model file | `fer_v4_final.keras` |
| Model size | Approximately 67.37 MB |

### Reproducibility and Evaluation Notes

- The training and validation split uses random seed 42.
- Class ordering must remain unchanged.
- Training and validation data must be kept separate.
- The model checkpoint is selected using validation Macro F1.
- The final test metrics are reported after model selection.
- The test partition was used in earlier experiments, which limits claims of fully independent final evaluation.
- The application preprocessing pipeline is not identical to the original FER-2013 pre-cropped image pipeline. Face detection and cropping can affect predictions on external photographs.

## 20. Limitations

- FER-2013 contains low-resolution 48 × 48 images.
- Class distribution is imbalanced.
- Fear and Sad expressions can be visually similar.
- Lighting, pose, occlusion and image quality can affect predictions.
- Haar Cascade detection may fail for certain face angles or difficult images.
- Real-world photographs may differ from the dataset's image distribution.
- The model's Softmax scores are not necessarily calibrated confidence values.
- Facial expression classification identifies visible image patterns; it does not establish a person's actual emotional state.

## 21. Future Enhancements

Possible future improvements include:

- Investigating misclassified Fear and Sad samples.
- Improving face alignment and preprocessing.
- Evaluating transfer-learning architectures such as MobileNet and ResNet.
- Exploring attention-based CNN architectures.
- Improving robustness under different lighting conditions.
- Evaluating on additional independent datasets.
- Adding real-time webcam-based prediction.
- Improving probability calibration.
- Developing a more comprehensive evaluation using an untouched external test dataset.

## 22. References

1. Goodfellow, I. J., et al. (2013). *Challenges in Representation Learning: A Report on Three Machine Learning Contests.*
2. [FER-2013 Dataset – Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
3. [TensorFlow Documentation](https://www.tensorflow.org/)
4. [Keras Documentation](https://keras.io/)
5. [OpenCV Documentation](https://docs.opencv.org/)
6. [Streamlit Documentation](https://docs.streamlit.io/)
7. [Scikit-learn Documentation](https://scikit-learn.org/)

---

## Author and Project Information

**Project:** Facial Expression Recognition Using CNN  
**Domain:** Deep Learning / Computer Vision  
**Dataset:** FER-2013  
**Model:** Final V4 CNN  
**Application:** Streamlit  
**Project Type:** Individual Academic Capstone Project

**GitHub Repository:**  
https://github.com/chaitanyaReddy4/Facial-Expression-Recognition

---

*This project is developed for educational and experimental purposes. Predictions represent classifications of visible facial patterns and should not be treated as psychological assessments or definitive measurements of human emotion.*
