# Fine-Tuning VGG16 Workshop

Conestoga College · CSCN8010 Fine Tuning ANN Workshop · Group 2

**Group 2 — Team Members**

- Sukhchain Singh
- Ubaid Ullah
- Ved Vishal Patel
- Koushik Balne

We used ImageNet-pretrained VGG16 to classify cats and dogs. We completed the frozen feature extraction baseline, fine-tuning of four upper convolutional layers, and the restored-checkpoint comparison. Validation accuracy improved from **97.70% to 98.10%**, and validation loss fell from **2.586138 to 2.102450**. The test split stayed reserved.

[Open the workshop notebook](CourseNotebooks/05D_fine_tuning_vgg16.ipynb). The introduction precedes the professor’s 51 original cells, including the supplied outputs and challenge. Our work starts below the challenge under **Group 2 — Workshop Implementation**.

## Dataset

We use the labeled training images from the [Kaggle Dogs vs Cats archive](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats). We select the same numbered images for cats and dogs, then verify counts, readability, and separation between splits. The notebook extracts only the selected images to `data/kaggle_dogs_vs_cats_small/`, with one directory per class in each split.

| Split | Indices per class | Cats | Dogs | Total |
| --- | --- | ---: | ---: | ---: |
| Training | 0–999 | 1,000 | 1,000 | 2,000 |
| Validation | 1000–1499 | 500 | 500 | 1,000 |
| Test | 1500–2499 | 1,000 | 1,000 | 2,000 |

Both models use the training and validation splits. The labeled test split stays reserved, and the unlabeled Kaggle competition images are excluded. The input is 180 × 180 RGB, with batch size 32, seed 42, cat = 0, dog = 1, and shuffling on the training split only. We apply VGG16 preprocessing once.

## Setup and reproduction

The notebook's saved outputs and the figures show the completed experiment. The dataset archives, model checkpoints, and run logs are Git-ignored and must be obtained separately to execute it.

### A. Continue from the transferred checkpoint

1. Obtain `vgg16_baseline_best.keras` privately from the group and verify the size of **72,066,894 bytes** and the SHA-256 in [Model files and Part 2 continuation](#model-files-and-part-2-continuation). On Windows, use `Get-FileHash -Algorithm SHA256 -LiteralPath models/vgg16_baseline_best.keras` after placing the file in `models/`.
2. For the optional local CPU verification, create `.venv` with the Windows setup below. Put the Kaggle archive in `Downloads` as `archive.zip`. Open the notebook from the repository root or `CourseNotebooks`, select the local `.venv` kernel, run the Group 2 setup in Sections 2–7, then run Sections 26–28 with `run_part1_in_scratch = False`. Skip Sections 8–25.
3. For the GPU continuation, connect the local notebook to the Colab T4 kernel in VS Code and run Section 29. Mount Drive and place the verified baseline in the project models folder described in Section 30, since Section 34 also checks that Drive copy. Upload the local notebook to Colab as a source file and make the Kaggle archive or a compatible archive with the same selected image bytes available. Section 30 verifies the archive and stages the data on local runtime storage.
4. Run Sections 30–33 in order. Section 31 runs the Group 2 setup from Sections 2–7 and the transferred checkpoint checks from Sections 26–28 in the T4 runtime. Continue with Sections 34–38 in the same kernel. Section 35 fits for up to five epochs. Sections 36–38 verify the selected checkpoint, evaluate it on the full training and validation splits, and generate the figures. Save the notebook outputs and download the JSON records and figures from the new Drive run directory.

### B. Reproduce Part 1 from ImageNet weights

Use a separate checkout or working copy. For a local setup with 64-bit Python 3.11 and the professor’s [requirements](requirements.txt), run the following commands from the repository root in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

1. Save the Kaggle download as `archive.zip` in `Downloads`, or set `archive_path` in the Group 2 imports cell in the working copy. Start a fresh kernel and run the Group 2 setup through Section 7. Keras downloads the ImageNet weights if its cache is empty.
2. Before running Sections 8–25, set `run_part1_in_scratch = True` in Section 26 and run that cell. It directs Part 1's existing model and figure saves to a new `logs/part1-.../` directory, protecting the transferred checkpoint and the recorded figures. Run Sections 8–25 to extract VGG16 features, train the classifier, and restore its lowest-validation-loss checkpoint. Run Sections 27–28 to verify the newly restored in-memory baseline.
3. Treat that baseline as a new run with its own checkpoint hash and measurements. Sections 29–38 currently reproduce the transferred-checkpoint experiment. Their staging, integrity checks, and reference tolerances are tied to the original transfer. To extend the Colab workflow to a fresh baseline, pass the new artifact's path, size, and SHA-256 through the checkpoint checks and use its measured GPU baseline as the comparison reference. A fresh run can differ numerically even with the same split and seed.

### Recorded environments

The recorded Part 1 run used CPU in the Windows Conda environment `mlp-workshop-fresh` with Python 3.11.18, TensorFlow 2.20.0, NumPy 2.3.4, Matplotlib 3.10.7, Pillow 12.0.0, IPython 9.7.0, and ipykernel 7.1.0. The requirements file lists the professor’s pins separately. The local history for the recorded Part 1 run keeps losses at the precision preserved in the epoch table and fit log. A fresh execution uses the Keras History values directly.

Phase 1 independently verified the transferred baseline on the Windows CPU with the same package versions and Keras 3.12.0 in an isolated `.venv`. Its full training and validation evaluations took 188.02 s and 94.45 s. The same baseline evaluation on the Colab Tesla T4 took 30.45 s and 9.82 s. The T4 run used Linux, Python 3.13.16, TensorFlow 2.21.0 with CUDA enabled, and Keras 3.15.1 for both the baseline comparison and fine-tuning.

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

## Fine-tuning and results

We copied the restored baseline and trained `block4_conv3`, `block5_conv1`, `block5_conv2`, `block5_conv3`, and the classifier with fresh RMSprop at `1e-5`, binary cross-entropy, and binary accuracy at threshold 0.5. This learning rate was 100 times smaller than the Part 1 rate. The nine earlier convolutions remained frozen. Weight checks confirmed updates in the four selected convolutions and both dense layers, and confirmed that the earlier convolutional weights stayed exactly the same.

| Parameter group | Frozen baseline | Fine-tuning |
| --- | ---: | ---: |
| Trainable convolutional | 0 | 9,439,232 |
| Trainable classifier | 3,277,313 | 3,277,313 |
| Total trainable | 3,277,313 | 12,716,545 |
| Frozen | 14,714,688 | 5,275,456 |
| Total | 17,992,001 | 17,992,001 |

Five epochs completed on the T4 in **79.19 s**. Early stopping reached its patience of two epochs at epoch 5, which was also the planned limit. These are the metrics logged during fitting.

| Epoch | Training accuracy | Validation accuracy | Training loss | Validation loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 98.65% | 97.50% | 1.101744 | 3.619133 |
| 2 | 99.55% | 97.20% | 0.180704 | 4.748743 |
| **3** | **99.65%** | **98.10%** | **0.226543** | **2.102450** |
| 4 | 99.80% | 97.70% | 0.149875 | 3.216557 |
| 5 | 99.85% | 97.90% | 0.027584 | 2.625454 |

Epoch 3 had the lowest validation loss and the highest validation accuracy in the fine-tuning run. We reloaded `vgg16_finetuned_best.keras` from epoch 3 and evaluated the restored checkpoints on the same T4. The fine-tuned checkpoint's SHA-256 was `62bb76200fefa20e25d8a8c589d711e28d6d6cb7dfe60508fdf179fa5561e116`.

| Metric | Restored GPU baseline | Restored fine-tuned | Signed change |
| --- | ---: | ---: | ---: |
| Training accuracy | 99.45% | 99.95% | +0.50 pp |
| Validation accuracy | 97.70% | 98.10% | +0.40 pp |
| Training loss | 0.583824 | 0.001334 | −0.582489 |
| Validation loss | 2.586138 | 2.102450 | −0.483688 |
| Training–validation accuracy gap | 1.75 pp | 1.85 pp | +0.10 pp |

The restored fine-tuned model classified **981 of 1,000** validation images correctly versus **977** for the restored baseline, and validation loss fell **18.70%**. Part 1 reached a historical peak validation accuracy of 98.20% at epoch 12. The comparison uses the minimum-validation-loss checkpoint from each run.

The widening accuracy gap and the increase in the validation-minus-training loss gap from 2.0023 to 2.1011 suggest some increase in overfitting despite the validation gains. Training loss continued to fall after epoch 3 while validation loss stayed above its minimum. These observations support retaining epoch 3. The experiment used a relatively small subset, one fine-tuning configuration and one run. The validation split guided checkpoint selection, the test split stayed reserved, and statistical significance and performance on other datasets remain untested.

- [Fine-tuning accuracy by epoch](figures/vgg16_finetuning_accuracy_by_epoch.png)
- [Fine-tuning loss by epoch](figures/vgg16_finetuning_loss_by_epoch.png)
- [Restored accuracy comparison](figures/vgg16_restored_accuracy_comparison.png)
- [Restored loss comparison](figures/vgg16_restored_loss_comparison.png)

## Course material

The original notebook and dataset split instructions come from the professor’s [ConvolutionalNeuralNetworks course repository](https://github.com/ProfEspinosaAIML/ConvolutionalNeuralNetworks/tree/03083f81a85413a4ce8523a46132d14d5473afb6). The original notebook credits François Chollet’s *Deep Learning with Python* examples and the Keras transfer learning guide.

**Part 1 and Part 2 are complete.** The required comparison and reflections appear in Sections 39–42 of the [workshop notebook](CourseNotebooks/05D_fine_tuning_vgg16.ipynb).
