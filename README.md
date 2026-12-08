# Fine-Tuning VGG16 Workshop

Conestoga College · CSCN8010 Fine Tuning ANN Workshop · Group 2

- **Sukhchain Singh** — Part 1, Feature Extraction Baseline
- **Ubaid Ullah** — Part 2, Fine-Tuning and Performance Comparison
- **Ved Vishal Patel**
- **Koushik Balne**

We use ImageNet-pretrained VGG16 to classify cats and dogs. Part 1 establishes the frozen feature extraction baseline. Part 2 will compare fine-tuning against the restored baseline.

[Open the workshop notebook](CourseNotebooks/05D_fine_tuning_vgg16.ipynb). The introduction precedes the professor’s 51 original cells, including the supplied outputs and challenge. Our work starts below the challenge under **Group 2 — Workshop Implementation**.

## Dataset

We use the labeled training images from the [Kaggle Dogs vs Cats archive](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats). We select the same numbered images for cats and dogs, then verify counts, readability, and separation between splits. The notebook extracts only the selected images to `data/kaggle_dogs_vs_cats_small/`, with one directory per class in each split.

| Split | Indices per class | Cats | Dogs | Total |
| --- | --- | ---: | ---: | ---: |
| Training | 0–999 | 1,000 | 1,000 | 2,000 |
| Validation | 1000–1499 | 500 | 500 | 1,000 |
| Test | 1500–2499 | 1,000 | 1,000 | 2,000 |

The baseline uses the training and validation splits. We reserved the labeled test split for later evaluation and excluded the unlabeled Kaggle competition images.

## Setup and reproduction

Use 64-bit Python 3.11 and the project’s [requirements](requirements.txt). From the repository root in PowerShell, run the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

1. Save the Kaggle download as `archive.zip` in the home directory’s `Downloads` folder. Adjust `archive_path` in the group imports cell if needed.
2. Open the [workshop notebook](CourseNotebooks/05D_fine_tuning_vgg16.ipynb) from the repository root or `CourseNotebooks/`.
3. Start a fresh Python kernel and run the Group 2 cells from Section 1 through Section 25. Keras downloads the ImageNet weights if its cache is empty. The notebook extracts features, trains the classifier, and regenerates the figures from the run’s history.

The recorded run used CPU in the Windows Conda environment `mlp-workshop-fresh` with Python 3.11.18, TensorFlow 2.20.0, NumPy 2.3.4, Matplotlib 3.10.7, Pillow 12.0.0, IPython 9.7.0, and ipykernel 7.1.0. The requirements file lists the professor’s pins separately. The local history for the recorded run keeps losses at the precision preserved in the epoch table and fit log. A fresh execution uses the Keras History values directly.

## Baseline architecture and training

Frozen VGG16 uses ImageNet weights with `include_top=False`. It maps preprocessed 180 × 180 RGB images to 5 × 5 × 512 feature maps. The classifier uses Flatten, Dense(256, linear), Dropout(0.5), and Dense(1, sigmoid). Only its 3,277,313 parameters are trainable.

We trained for 20 epochs with batches of 32, shuffling, seed 42, RMSprop at 0.001, and binary cross-entropy. We selected the checkpoint with the lowest validation loss.

| Measurement | Epoch | Train accuracy | Validation accuracy | Train loss | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final epoch | 20 | 100.00% | 97.90% | 0.00000 | 4.74760 |
| Lowest validation loss during fitting | 2 | 97.55% | 97.70% | 3.70071 | 2.58614 |
| Highest validation accuracy during fitting | 12 | 99.35% | 98.20% | 0.98640 | 4.14310 |
| **Restored checkpoint evaluation** | **2** | **99.45%** | **97.70%** | **0.58382** | **2.58614** |

The restored checkpoint is the Part 2 reference. Its accuracy gap was 1.75 percentage points. Training loss approached zero while validation loss fluctuated above its early minimum, suggesting overfitting in later epochs.

![Training and validation accuracy across 20 epochs, with the selected checkpoint and highest validation accuracy marked](figures/baseline_accuracy.png)

![Training and validation loss across 20 epochs, with the minimum validation loss marked](figures/baseline_loss.png)

## Model files and Part 2 continuation

- `models/baseline_classifier_best.keras` contains the best classifier.
- `models/vgg16_baseline_best.keras` contains the frozen base and restored epoch 2 classifier.
- `models/baseline_history.json` contains the epoch history and restored evaluation.

Model files and local history are Git-ignored. Transfer the combined model separately and verify the recorded artifact’s SHA-256 below.

`92b51e0d9628345794ffc0b78c5caa4978cdf34f48a6e9e88c0e3bbb5532e6e9`

Load with `compile=False`. The combined model expects `(None, 180, 180, 3)` inputs already processed once by `tf.keras.applications.vgg16.preprocess_input`. It outputs one sigmoid probability for dog, with cat mapped to 0 and dog to 1. Keras reported a variable-count mismatch for the nested RMSprop state. Frozen weights, classifier weights, and validation predictions passed verification.

Verify the restored baseline on the same validation split before fine-tuning. Keep the splits and preprocessing fixed, select upper convolutional layers to unfreeze, and recompile with a fresh optimizer and a lower learning rate. Compare against the restored checkpoint row above.

## Course material

The original notebook and dataset split instructions come from the professor’s [ConvolutionalNeuralNetworks course repository](https://github.com/ProfEspinosaAIML/ConvolutionalNeuralNetworks/tree/03083f81a85413a4ce8523a46132d14d5473afb6). The original notebook credits François Chollet’s *Deep Learning with Python* examples and the Keras transfer learning guide.

**Part 1 is complete. Part 2 is pending.**
