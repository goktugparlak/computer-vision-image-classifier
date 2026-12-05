# Computer Vision Image Classifier

An end-to-end image classification project built with PyTorch, torchvision, and Streamlit.

The project trains image classification models on CIFAR-10 and provides both command-line and web-based inference.

## Features

- Multi-class image classification on CIFAR-10
- Custom convolutional neural network (CNN)
- Image preprocessing and data augmentation
- Mini-batch training and validation
- Model checkpointing based on validation accuracy
- Transfer learning support with pretrained ResNet18
- Inference with Top-K confidence scores
- Command-line prediction interface
- Streamlit interface for image upload and prediction
- Training metrics saved as JSON

## Classes

The model predicts one of 10 CIFAR-10 classes:

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck


## Results

Both models were trained using the CIFAR-10 dataset with the following split:

- Training set: 45,000 images
- Validation set: 5,000 images
- Test set: 10,000 images

The dataset was split using a fixed random seed of 42.
Data augmentation was applied only to the training set.

The best checkpoint was selected based on validation accuracy
and evaluated on the test set after training.

| Model | Epochs | Best Validation Accuracy | Test Accuracy |
|---|---:|---:|---:|
| Custom CNN | 10 | 77.78% | 75.90% |
| ResNet18 (Frozen Backbone) | 5 | 81.40% | 79.73% |

### Key Findings

- ResNet18 improved test accuracy by 3.83 percentage points.
- The pretrained ResNet18 achieved higher validation accuracy after
  one epoch than the Custom CNN achieved after ten epochs.
- Only the final classification layer of ResNet18 was trained.
- Both models were trained on an NVIDIA Tesla T4 GPU using Google Colab.

Training metrics for each epoch are available in:

- `results/custom_metrics.json`
- `results/resnet_metrics.json`

- 
### Per-Class Analysis

Per-class precision, recall, F1-scores and confusion matrices
are available in `results/`, generated with `evaluate_per_class.py`.

| Class | Custom CNN Recall | ResNet18 Recall |
|---|---:|---:|
| Truck | 73.4% | 91.2% |
| Dog | 58.8% | 84.0% |
| Cat | 66.8% | 57.0% |
| Deer | 76.5% | 69.8% |
| Automobile | 93.9% | 91.4% |

#### Key Observations

- ResNet18 achieved higher overall test accuracy, but did not
  outperform the Custom CNN on every class.
- The Custom CNN performed better on cats and deer.
- The Custom CNN misclassified 228 dogs as cats, while ResNet18
  misclassified 214 cats as dogs.
- ResNet18 achieved substantial improvements on trucks and dogs.
- Overall accuracy alone is insufficient to identify class-specific
  weaknesses and determine the most suitable model for a use case.

#### Confusion Matrices

**Custom CNN**

![Custom CNN Confusion Matrix](results/custom_test_confusion_matrix.png)

**ResNet18**

![ResNet18 Confusion Matrix](results/resnet_test_confusion_matrix.png)



## Project Structure

```text
computer-vision-image-classifier/
|
|-- app.py
|-- train.py
|-- predict.py
|-- compare_models.py
|-- evaluate_per_class.py
|
|-- models/
|   |-- __init__.py
|   |-- cnn.py
|   `-- transfer_model.py
|
|-- utils/
|   |-- __init__.py
|   |-- constants.py
|   |-- data.py
|   `-- training.py
|
|-- saved_models/
|-- results/
|-- data/
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Setup

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Training

### Custom CNN

```bash
python train.py --model custom --epochs 10
```

CIFAR-10 is downloaded automatically on the first run.

The best checkpoint is saved to:

```text
saved_models/custom_best.pth
```

### ResNet18 Transfer Learning

```bash
python train.py --model resnet --epochs 5
```

The first run may download pretrained ResNet18 weights.

The best checkpoint is saved to:

```text
saved_models/resnet_best.pth
```

## Prediction

After training a model, classify an image from the command line:

```bash
python predict.py --image path/to/image.jpg --model custom --top-k 3
```

Example output:

```text
Using device: cpu

Predictions:
1. cat: 64.29%
2. dog: 35.18%
3. horse: 0.16%
```

## Streamlit App

Start the web interface with:

```bash
python -m streamlit run app.py
```

Then open the local URL displayed in the terminal.

The app allows you to:

- upload an image
- select a trained model
- run inference
- view Top-K predicted classes and confidence scores

## Model Comparison

After training both models:

```bash
python compare_models.py
```

This compares their best validation accuracy and final test accuracy.


## Detailed Model Evaluation

To generate per-class metrics and confusion matrices:

```bash
python evaluate_per_class.py --model custom --split test
python evaluate_per_class.py --model resnet --split test
```

For validation-based error analysis:

```bash
python evaluate_per_class.py --model custom --split val
python evaluate_per_class.py --model resnet --split val
```

The evaluation includes:

- Overall accuracy
- Per-class precision, recall and F1-score
- Macro-averaged metrics
- Most common classification mistakes
- Confusion matrix visualization
- JSON export of evaluation results
```


## How Prediction Works

```text
Uploaded image
      |
      v
Preprocessing
      |
      v
Trained model
      |
      v
Logits
      |
      v
Softmax
      |
      v
Class probabilities
      |
      v
Top-K predictions
```

## Notes

CIFAR-10 contains small 32x32 images. The application can accept larger images, but a model trained exclusively on CIFAR-10 may not generalize well to arbitrary real-world photographs.

This project is intended as a portfolio and learning project demonstrating an end-to-end computer vision workflow including data loading, preprocessing, training, validation, checkpointing, inference, and deployment through a simple web interface.
