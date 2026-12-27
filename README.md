# Retinal Disease Detection Using Deep Learning on OCT Images

## Overview
This project develops a deep learning-based system to classify retinal Optical Coherence Tomography (OCT) images into four categories: Choroidal Neovascularization (CNV), Diabetic Macular Edema (DME), Drusen, and Normal.

A custom Convolutional Neural Network (CNN) and multiple transfer learning architectures were implemented and evaluated using PyTorch. Grad-CAM was used to visualize image regions influencing model predictions.

## Technologies Used
- Python
- PyTorch and Torchvision
- NumPy and Matplotlib
- Streamlit
- PIL
- Kaggle

## Dataset
OCT2017 dataset containing four classes:
- CNV
- DME
- DRUSEN
- NORMAL

The dataset was divided into training, validation and testing sets.

## Models Implemented
- Custom CNN
- ResNet18
- MobileNetV2
- VGG16
- DenseNet121

## Best Experimental Result
The Custom CNN with L2 regularization achieved:

- Accuracy: 92.80%
- Precision: 93.72%
- Recall: 92.80%
- F1-score: 92.68%

These results are exploratory because the test set was reused during optimization.

## Explainability
Grad-CAM visualization was implemented to highlight image regions that influenced model predictions.

## Streamlit Application
The application allows users to:
1. Upload an OCT image.
2. View the predicted class.
3. View prediction confidence and class probabilities.
4. Visualize Grad-CAM heatmaps.

## Running the Application

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run:

```bash
python -m streamlit run app.py
```

Place the trained checkpoint `custom_cnn_l2.pth` in the same directory as `app.py`.

## Project Structure

```text
retinal-disease-detection/
├── Retinal_Disease_Detection.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Disclaimer
This project is an educational prototype and is not intended for medical diagnosis or clinical decision-making.

## Author
Shahana Anver Sadiq