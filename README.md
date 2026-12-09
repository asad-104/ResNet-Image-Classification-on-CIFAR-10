# ResNet Image Classification on CIFAR-10

A custom Residual Network (ResNet) built from scratch in TensorFlow/Keras to classify the
10 CIFAR-10 image classes. It reaches **93.77% accuracy** on a held-out test split.

Group 11 assignment for **Deep Learning (CSC60904)**, Taylor's University, September 2025.
Part 2 (Implementation & Evaluation) of the assignment is in this notebook; it was built and run in Google Colab on a T4 GPU.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **93.77%** |
| Test loss | 0.1917 |
| Macro F1-score | 0.937 |
| Misclassified test images | 374 / 6,000 |
| Best epoch (early stopping) | 33 of 43 run |
| Parameters | 699,978 |

Per-class results on the test split:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.941 | 0.935 | 0.938 |
| automobile | 0.980 | 0.985 | 0.983 |
| bird | 0.930 | 0.933 | 0.932 |
| cat | 0.864 | 0.865 | 0.864 |
| deer | 0.951 | 0.938 | 0.945 |
| dog | 0.928 | 0.818 | 0.870 |
| frog | 0.903 | 0.977 | 0.938 |
| horse | 0.941 | 0.955 | 0.948 |
| ship | 0.980 | 0.980 | 0.980 |
| truck | 0.960 | 0.990 | 0.975 |

Cats and dogs are the hardest classes: 59 dogs were predicted as cats and 29 cats as dogs.

### Training curves
![Training and validation accuracy and loss](assets/training_curves.png)

### Confusion matrix
![Confusion matrix](assets/confusion_matrix.png)

### Predictions and errors
![Test predictions with class probabilities](assets/test_predictions.png)
![Misclassified samples](assets/misclassified_samples.png)

### Grad-CAM
![Grad-CAM heatmap](assets/gradcam_heatmap.png)

## Method

**Data.** The 50,000 training and 10,000 test images of CIFAR-10 are combined and split
again with stratification into 80% train (48,000), 10% validation (6,000) and 10% test
(6,000), using `random_state=42`. Pixels are scaled to [0, 1] and labels one-hot encoded.
Note that the reported test accuracy is on this 6,000-image split, not on the official
10,000-image CIFAR-10 test set.

**Augmentation.** `ImageDataGenerator` with rotation (±15°), width/height shift (10%),
horizontal flip and zoom (10%).

![Sample training images](assets/sample_training_images.png)
![Augmented samples](assets/augmented_samples.png)

**Model.** A compact ResNet:

- Stem: 3×3 conv (32 filters) + batch normalization
- 6 residual blocks: 2 × 32, 2 × 64, 2 × 128 filters; the first 64- and 128-filter blocks
  downsample with stride 2 and a 1×1 projection shortcut
- Each block: two 3×3 conv + batch norm layers, added to the shortcut, then ReLU
- Global average pooling → dropout (0.5) → dense softmax (10 classes)

**Training.** Adam (learning rate 1e-3), categorical cross-entropy, batch size 64, up to
100 epochs, with:

- `ModelCheckpoint` saving the best model by validation accuracy
- `ReduceLROnPlateau` (halve learning rate after 5 epochs without improvement in validation loss)
- `EarlyStopping` (patience 10 on validation loss, restore best weights)

Training stopped at epoch 43 and restored the weights from epoch 33.

**Evaluation.** Test accuracy and loss, classification report, confusion matrix,
misclassified samples, prediction probabilities and Grad-CAM heatmaps on the last
residual block (`activation_5`).

## Repository structure

```
├── notebooks/
│   └── resnet_cifar10_image_recognition.ipynb   # full pipeline with saved outputs
├── assets/                                      # figures taken from the notebook outputs
├── requirements.txt
└── README.md
```

## Running it

The notebook was written for Google Colab:

1. Open `notebooks/resnet_cifar10_image_recognition.ipynb` in Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. The notebook mounts Google Drive and saves the model, the training
   history and plots to `/content/drive/MyDrive/Brave_11_Results/`.

The evaluation cells reload the saved model from Drive
(`/content/drive/MyDrive/Brave_11_Image_Recognition_final.keras`), so adjust that path
if you run training in a fresh environment.

To run locally instead, install the dependencies and remove or replace the
`google.colab` Drive cell and the Drive paths:

```bash
pip install -r requirements.txt
```

The original run used TensorFlow 2.19.0 and Python 3.12.

## Course

Deep Learning (CSC60904), Taylor's University, September 2025 semester, Group 11.
