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

The workshop uses the labeled images from [Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats). The course starts with about 25,000 images from the training archive and prepares a subset of 5,000.

| Split | Images per class | Total |
| --- | ---: | ---: |
| Train | 1,000 | 2,000 |
| Validation | 500 | 1,000 |
| Test | 1,000 | 2,000 |

Place the prepared subset at `data/kaggle_dogs_vs_cats_small/`, with `cat/` and `dog/` directories inside each of `train/`, `validation/`, and `test/`. The official notebook loads 180 × 180 images in batches of 32. Follow [notebook 05A](https://github.com/ProfEspinosaAIML/ConvolutionalNeuralNetworks/blob/03083f81a85413a4ce8523a46132d14d5473afb6/CourseNotebooks/05A_asirra_the_dogs_vs_cats_dataset.ipynb) when preparing the data. Its example expects paths such as `Cat/0.jpg` and `Dog/0.jpg`. Check the extracted archive's layout and filenames before using the split script.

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

Open `CourseNotebooks/05D_fine_tuning_vgg16.ipynb` in JupyterLab. The supplied examples assume a working directory of `CourseNotebooks/`. The first VGG16 run requires access to download the ImageNet weights if they are absent from the local Keras cache.

## Course material attribution

The notebook comes from the professor's [ConvolutionalNeuralNetworks course repository](https://github.com/ProfEspinosaAIML/ConvolutionalNeuralNetworks/tree/03083f81a85413a4ce8523a46132d14d5473afb6). The original notebook credits François Chollet's *Deep Learning with Python* examples and references the Keras transfer learning guide. The group introduction identifies the supplied examples, saved outputs, and challenge.

## Implementation status

Step 1 covers project setup. Dataset preparation, the baseline, fine-tuning, and the comparison are pending. Saved outputs in the course notebook are part of the supplied examples. Group 2 has recorded no experimental results.
