# Brain Tumor Detection AI

A Deep Learning project to detect brain tumors from MRI scans. This model classifies MRI images into 4 categories: **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**.

## Project Overview
This project uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to analyze MRI images. It achieves approximately **90% accuracy** on the test dataset.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd brain_tumor_detection
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Dataset
The dataset should be organized as follows:
```
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

## Usage

### 1. Training
To train the model from scratch:
```bash
python src/train.py
```
This will save the trained model to `brain_tumor_model.keras` and a training history plot to `training_history.png`.

### 2. Prediction
To predict the class of a single image:
```bash
python src/predict.py <path_to_image>
```
Example:
```bash
python src/predict.py dataset/Testing/pituitary/Te-pi_0233.jpg
```

### 3. Evaluation
To evaluate the model on the entire test dataset and generate a confusion matrix:
```bash
python src/evaluate.py
```

## Results
- **Overall Accuracy**: ~90%
- **Confusion Matrix**:
  ![Confusion Matrix](confusion_matrix.png)

## License
[MIT License](LICENSE)
