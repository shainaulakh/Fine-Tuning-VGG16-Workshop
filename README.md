# Fine-Tuning VGG16 Workshop

Conestoga College · CSCN8010 Fine Tuning ANN Workshop · Group 2

## Group members

- Sukhchain Singh — Part 1, Feature Extraction Baseline
- Ubaid Ullah — Part 2, Fine-Tuning and Comparison
- Ved Vishal Patel
- Koushik Balne

## Workshop objective

Use ImageNet-pretrained VGG16 to classify cats and dogs. Establish a feature extraction baseline, then measure how fine-tuning affects validation accuracy and overfitting.

## Dataset

The workshop uses the labeled images from the [Dogs vs Cats dataset on Kaggle](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats). The archive contains 12,500 labeled cat images, 12,500 labeled dog images, and 12,500 unlabeled competition test images. Our 5,000-image subset comes entirely from the labeled images.

| Split | Images per class | Total |
| --- | ---: | ---: |
| Train | 1,000 | 2,000 |
| Validation | 500 | 1,000 |
| Test | 1,000 | 2,000 |

The Group 2 implementation writes the subset to `data/kaggle_dogs_vs_cats_small/`, with `cat/` and `dog/` inside each of `train/`, `validation/`, and `test/`. It reads names such as `train/train/cat.0.jpg` directly from the ZIP and uses indices 0–999 for training, 1000–1499 for validation, and 1500–2499 for testing in each class. These ranges follow [course notebook 05A](https://github.com/ProfEspinosaAIML/ConvolutionalNeuralNetworks/blob/03083f81a85413a4ce8523a46132d14d5473afb6/CourseNotebooks/05A_asirra_the_dogs_vs_cats_dataset.ipynb).

## Feature extraction and fine-tuning

1. **Feature extraction baseline.** Load VGG16 without its ImageNet classifier, freeze the convolutional base, and train a custom binary classifier. Record training and validation accuracy.
2. **Fine-tuning and comparison.** Unfreeze a few upper convolutional layers, keep earlier layers frozen, and continue training with a low learning rate. Compare validation accuracy and signs of overfitting against the baseline.

## Project structure

```text
Fine-Tuning-VGG16-Workshop/
├── .gitignore
├── CourseNotebooks/
│   └── 05D_fine_tuning_vgg16.ipynb
├── README.md
└── requirements.txt
```

Dataset files and model checkpoints are stored locally in `data/` and `CourseNotebooks/models/`, respectively.

## Setup

Use 64-bit Python 3.11 with a project-local virtual environment. TensorFlow 2.19 runs on CPU in native Windows. See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for Windows prerequisites.

From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
.\.venv\Scripts\python.exe -m jupyterlab
```

### Run the Group 2 dataset section

1. Download [Dogs vs Cats from Kaggle](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats) and save the ZIP as `archive.zip` in your home directory's `Downloads` folder. If you keep the ZIP elsewhere, update `archive_path` in the Group 2 imports cell.
2. Open `CourseNotebooks/05D_fine_tuning_vgg16.ipynb` in JupyterLab with a Python 3.11 kernel. Start from the repository root or `CourseNotebooks/`.
3. Restart the kernel, scroll below the official challenge to **Group 2 — Workshop Implementation**, and run that section from top to bottom. Use the group section only. The preparation cell verifies and reuses matching files on subsequent runs and leaves the ZIP intact.

The loaders use 180 × 180 RGB images, binary labels, and batches of 32. They shuffle training with seed 42 and keep validation and test order fixed. Raw and VGG16-preprocessed datasets are both available.

### Frozen VGG16 baseline

Sections 8–13 load VGG16 with ImageNet weights, `include_top=False`, and input shape `(180, 180, 3)`. Keras downloads the official weights on the first run if its local cache is empty. The frozen base has 14,714,688 parameters and produces a `(5, 5, 512)` feature map per image.

We extract features from the preprocessed training and validation batches and collect each batch's labels alongside its features. The test split remains reserved for final evaluation.

| Split | Feature array | Label array |
| --- | --- | --- |
| Train | `(2000, 5, 5, 512)` | `(2000, 1)` |
| Validation | `(1000, 5, 5, 512)` | `(1000, 1)` |

The classifier uses Flatten, Dense(256) with the default linear activation, Dropout(0.5), and Dense(1) with sigmoid. Its 3,277,313 trainable parameters are compiled with RMSprop at 0.001, binary cross-entropy, and accuracy. The combined `baseline_model` shares those classifier weights and expects **already VGG16-preprocessed image inputs**.

### Baseline training

To reproduce the baseline in a fresh kernel, run the Group 2 sections in order through Section 18. Section 11 computes the training and validation features, so a private feature cache is optional. The reported run reused the local snapshot after checking its provenance, all labels, and sample feature maps against the current model and datasets.

We trained only the classifier for 20 epochs with batches of 32, shuffled training features, seed 42, and RMSprop at a learning rate of 0.001. The loss was binary cross-entropy. The checkpoint tracks the lowest validation loss across all epochs. The test split was reserved for later evaluation.

| In-training measurement | Epoch | Training accuracy | Validation accuracy | Training loss | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final epoch | 20 | 100.00% | 97.90% | 0.00000 | 4.74760 |
| Lowest validation loss | 2 | 97.55% | 97.70% | 3.70071 | 2.58614 |

The highest validation accuracy was **98.20% at epoch 12**, with validation loss **4.14310**. After restoring epoch 2 and evaluating with dropout disabled, training accuracy was **99.45%** (loss **0.58382**) and validation accuracy was **97.70%** (loss **2.58614**), a **1.75 percentage-point** gap. The combined model uses these restored weights. Local artifacts are excluded from Git.

- `models/baseline_classifier_best.keras` holds the best classifier.
- `models/vgg16_baseline_best.keras` holds the frozen VGG16 base and restored classifier. It expects already VGG16-preprocessed images.
- `models/baseline_history.json` records the epoch metrics, selected checkpoint, and restored evaluation.

Use the restored epoch 2 evaluation as the baseline for the future fine-tuning comparison. The local history for this run preserves epoch losses at the precision recorded in the notebook table and fit log. A fresh run writes metrics directly from Keras History.

The combined model is loaded with `compile=False` for inference. Keras reported a variable-count mismatch while loading the nested classifier's RMSprop state. The frozen VGG16 weights, restored classifier weights, and validation predictions all passed verification.

### Tested environment

The dataset and frozen VGG16 sections ran on CPU in the existing Windows Conda environment `mlp-workshop-fresh` with Python 3.11.18, TensorFlow 2.20.0, NumPy 2.3.4, Matplotlib 3.10.7, Pillow 12.0.0, IPython 9.7.0, and ipykernel 7.1.0. The requirements file uses the professor's pins for TensorFlow 2.19.0, NumPy 2.1.3, Matplotlib 3.10.3, Pillow 11.3.0, and IPython 9.4.0. The saved outputs use the tested Conda versions.

## Course material attribution

The notebook comes from the professor's [ConvolutionalNeuralNetworks course repository](https://github.com/ProfEspinosaAIML/ConvolutionalNeuralNetworks/tree/03083f81a85413a4ce8523a46132d14d5473afb6). The original notebook credits François Chollet's *Deep Learning with Python* examples and references the Keras transfer learning guide. The group introduction identifies the supplied examples, saved outputs, and challenge.

## Implementation status

Milestones 1–4 cover project setup, dataset preparation, frozen VGG16 feature extraction, and classifier training and validation. Final plots, test evaluation, fine-tuning, and comparison are pending.
