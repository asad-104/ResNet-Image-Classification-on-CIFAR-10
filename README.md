<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img src="assets/banner-light.svg" width="100%" alt="ResNet on CIFAR-10: a compact residual network built from scratch in TensorFlow/Keras. 93.77% accuracy on a held-out split.">
</picture>

<p align="center">
  <a href="https://colab.research.google.com/github/asad-104/ResNet-Image-Classification-on-CIFAR-10/blob/main/notebooks/resnet_cifar10_image_recognition.ipynb"><img src="https://img.shields.io/badge/Open_in-Colab-0F766E?style=flat-square" alt="Open the notebook in Google Colab"></a>
  <img src="https://img.shields.io/badge/Python-3.12-0F766E?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/TensorFlow-2.19-0F766E?style=flat-square" alt="TensorFlow 2.19">
  <img src="https://img.shields.io/badge/Group_11-coursework-0F766E?style=flat-square" alt="Group 11 coursework">
</p>

A custom Residual Network (ResNet) built from scratch in TensorFlow/Keras to classify the 10 CIFAR-10 image classes. It reaches **93.77% accuracy** and **0.937 macro F1** on a held-out test split, and uses Grad-CAM to show which parts of an image drove each prediction.

Group 11 assignment for **Deep Learning (CSC60904)**, Taylor's University, September 2025. Part 2 (Implementation & Evaluation) of the assignment is in the notebook; it was built and run in Google Colab on a T4 GPU.

<table>
<tr>
<td width="62%"><img src="assets/test_predictions.png" width="100%" alt="Test images with the model's predicted class and class probabilities."></td>
<td width="38%"><img src="assets/gradcam_heatmap.png" width="100%" alt="Grad-CAM heatmap over a test image, highlighting the regions that drove the prediction."></td>
</tr>
<tr>
<td align="center"><sub>Predictions with class probabilities</sub></td>
<td align="center"><sub>Grad-CAM: where the model looked</sub></td>
</tr>
</table>

## Results at a glance

| Metric | Value |
|---|---|
| Test accuracy | **93.77%** |
| Test loss | 0.1917 |
| Macro F1-score | 0.937 |
| Misclassified test images | 374 / 6,000 |
| Best epoch (early stopping) | 33 of 43 run |
| Parameters | 699,978 |

Cats and dogs are the hardest classes: 59 dogs were predicted as cats and 29 cats as dogs.

<details>
<summary><b>Per-class results, training curves and confusion matrix</b></summary>
<br>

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

![Training and validation accuracy and loss](assets/training_curves.png)

![Confusion matrix](assets/confusion_matrix.png)

![Misclassified samples](assets/misclassified_samples.png)

</details>

## Architecture

```mermaid
flowchart TB
  subgraph features ["Feature extractor"]
    direction LR
    IN[32×32×3 image] --> STEM[3×3 conv, 32<br/>+ batch norm] --> B1[2 residual blocks<br/>32 filters] --> B2[2 residual blocks<br/>64 filters, stride 2] --> B3[2 residual blocks<br/>128 filters, stride 2]
  end
  subgraph head ["Classifier head"]
    direction LR
    GAP[Global average pooling] --> DO[Dropout 0.5] --> OUT[Dense softmax<br/>10 classes]
  end
  features --> head
```

Each residual block has two 3×3 conv + batch-norm layers, added to the shortcut, then ReLU. The first 64- and 128-filter blocks downsample with stride 2 and a 1×1 projection shortcut. Grad-CAM heatmaps are computed on the last residual block.

<details>
<summary><b>How to run</b></summary>
<br>

The notebook was written for Google Colab:

1. Open `notebooks/resnet_cifar10_image_recognition.ipynb` in Colab (or use the badge above).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. The notebook mounts Google Drive and saves the model, the training history and plots to `/content/drive/MyDrive/Brave_11_Results/`.

The evaluation cells reload the saved model from Drive (`/content/drive/MyDrive/Brave_11_Image_Recognition_final.keras`), so adjust that path if you run training in a fresh environment.

To run locally instead, install the dependencies and remove or replace the `google.colab` Drive cell and the Drive paths:

```bash
pip install -r requirements.txt
```

The original run used TensorFlow 2.19.0 and Python 3.12.

</details>

<details>
<summary><b>Evaluation method</b></summary>
<br>

**Data.** The 50,000 training and 10,000 test images of CIFAR-10 are combined and split again with stratification into 80% train (48,000), 10% validation (6,000) and 10% test (6,000), using `random_state=42`. Pixels are scaled to [0, 1] and labels one-hot encoded.

**Augmentation.** `ImageDataGenerator` with rotation (±15°), width/height shift (10%), horizontal flip and zoom (10%).

![Sample training images](assets/sample_training_images.png)
![Augmented samples](assets/augmented_samples.png)

**Training.** Adam (learning rate 1e-3), categorical cross-entropy, batch size 64, up to 100 epochs, with:

- `ModelCheckpoint` saving the best model by validation accuracy
- `ReduceLROnPlateau` (halve learning rate after 5 epochs without improvement in validation loss)
- `EarlyStopping` (patience 10 on validation loss, restore best weights)

Training stopped at epoch 43 and restored the weights from epoch 33.

**Evaluation.** Test accuracy and loss, classification report, confusion matrix, misclassified samples, prediction probabilities and Grad-CAM heatmaps on the last residual block (`activation_5`).

</details>

<details>
<summary><b>Limitations</b></summary>
<br>

- **Not the official test set.** The reported accuracy is on a 6,000-image split re-drawn from the combined CIFAR-10 data, not on the official 10,000-image test set, so it is not directly comparable with published CIFAR-10 results.
- **Cats and dogs.** They are the weakest classes (F1 0.864 and 0.870), with 59 dogs predicted as cats.
- **Grad-CAM is shown for one example image.** It is a visual aid, not proof of what the model learned.

</details>

<details>
<summary><b>Project structure</b></summary>
<br>

```
├── notebooks/
│   └── resnet_cifar10_image_recognition.ipynb   # full pipeline with saved outputs
├── assets/                                      # figures from the notebook outputs, and the banner
├── requirements.txt
└── README.md
```

</details>

## Built with

Python 3.12, TensorFlow/Keras 2.19, scikit-learn, NumPy, Matplotlib, seaborn and OpenCV, on Google Colab (T4 GPU).

**AI assistance:** this README was restructured with Claude Code (Anthropic) in December 2026. The notebook and its results are Group 11's work.

## Course

Deep Learning (CSC60904), Taylor's University, September 2025 semester, Group 11. No licence is granted: this is group coursework, so please ask before reusing it.
