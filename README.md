# PRISM

**Independent research into AI-generated image detection using custom deep-learning models.**

<p align="left">
  <img src="https://img.shields.io/badge/PyTorch-2.14%2B-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Focus-Computer%20Vision-5865F2" />
</p>

PRISM is a machine-learning research project focused on training and evaluating custom neural networks that classify images as real or AI-generated. The work covers model development, controlled training, benchmark evaluation, cross-generator testing, and error analysis.

PRISM is connected to **[TruthLens](TruthLens/)**, the synthetic-media analysis application. TruthLens is the application; PRISM contains the model research and experiments.

## Results

### Model C — current evaluation

Model C is a custom CNN trained from random initialisation. It was evaluated on the held-out CIFAKE test set and a separate GenImage sample.

| Metric | CIFAKE | GenImage |
|---|---:|---:|
| Test images | 20,000 | 4,800 |
| Accuracy | **95.84%** | **72.17%** |
| Precision | 95.35% | 78.88% |
| AI recall | 96.39% | 60.54% |
| F1 score | 95.87% | 68.51% |

GenImage contained 2,400 AI-generated and 2,400 real images. Model C classified 1,453 AI images correctly and missed 947. The difference between the CIFAKE and GenImage results shows that performance on one dataset does not guarantee performance on images from other generators.

**These are benchmark results, not a claim of reliable real-world detection.**

### Earlier experiments

| Experiment | Evaluation | Accuracy | Notes |
|---|---|---:|---|
| Model A | GenImage sample, 400 images | 49.25% | Early custom-CNN baseline |
| Model B | GenImage sample, 400 images | 52.75% | JPEG-augmentation experiment |
| Model B | CIFAKE official test, 20,000 images | 95.605% | Separate held-out evaluation |
| Model C | CIFAKE official test, 20,000 images | 95.84% | Current custom-CNN evaluation |
| Model C | GenImage sample, 4,800 images | 72.17% | Cross-generator evaluation |

The Model A/B GenImage sample and Model C GenImage evaluation are different test samples and should not be treated as a direct head-to-head comparison.

## Model C

**Architecture:** custom convolutional neural network  
**Initialisation:** random; no pretrained image backbone  
**Trainable parameters:** 889,633  
**Input:** 64 × 64 RGB  
**Output:** one binary-classification logit  
**Training framework:** PyTorch

The network uses five convolutional stages with channel widths of 32, 64, 96, 128, and 160. Each stage contains two convolution layers with batch normalisation and ReLU activation. Adaptive average pooling and a small fully connected head produce the final prediction.

Labels use the mapping `REAL = 0`, `AI-generated = 1`. Predictions in the reported evaluation use a sigmoid probability threshold of 0.5.

### Model C training run

- Dataset: CIFAKE
- Training split: 90,000 images
- Validation split: 10,000 images
- Official test split: 20,000 images, kept separate from training and validation
- Input resolution: 64 × 64
- Batch size: 64
- Maximum epochs: 20
- Optimizer: AdamW
- Loss: BCEWithLogitsLoss
- Random seed: 42
- Hardware: Google Colab NVIDIA T4
- Best checkpoint: epoch 6
- Early stopping: epoch 11

The selected checkpoint was chosen using validation loss. Recovery checkpoints from interrupted runs are retained separately from the selected evaluation checkpoint.

## Experiment history

- **Model A:** early custom-CNN baseline and a small GenImage comparison.
- **Model B:** JPEG-augmentation training and preprocessing checks across original, JPEG quality 95, JPEG quality 75, and PNG versions of a 400-image sample.
- **Model C:** larger from-scratch CNN run, followed by CIFAKE and GenImage evaluation.
- **PRISM-Net:** planned next architecture; it has not yet been trained or evaluated.

The Model B preprocessing check covered 1,600 rows (400 per condition). The reported differences between encoding conditions were small on this sample; this does not establish general compression robustness.

## Evaluation details

Model C confusion matrices use rows `[REAL, AI]` and columns `[REAL, AI]`.

**CIFAKE**

```text
                 Pred REAL   Pred AI
Actual REAL         9,530       470
Actual AI              361     9,639
```

**GenImage**

```text
                 Pred REAL   Pred AI
Actual REAL         2,011       389
Actual AI              947     1,453
```

The GenImage sample contains 4,800 images, balanced between real and AI-generated images. It covers eight generator groups: ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.4, Stable Diffusion 1.5, VQDM, and Wukong.

Generator-specific Model C metrics are not reported because the alignment between prediction rows and source-image metadata has not yet been verified.

## Repository contents

```text
PRISM/
├── research/
│   ├── experiments/
│   │   └── cifake_cnn/       # Custom CNN implementation and tests
│   ├── data/                 # Dataset location (ignored by Git)
│   └── ...
├── TruthLens/                # Synthetic-media analysis application
└── .github/                  # Repository automation
```

The research archive includes training code, configurations, logs, evaluation summaries, per-image predictions, false-negative records, comparison files, and selected visual analyses. Model checkpoints and larger generated artifacts are kept outside ordinary Git history and are intended for a versioned release or artifact bundle.

Raw CIFAKE and GenImage datasets are not stored in this repository. Dataset archives remain in their source locations. Notebooks and duplicate files are checked before selecting canonical copies.

## Running the CIFAKE CNN experiment

From the repository root, create and activate a Python environment, install the research dependencies, and make the CIFAKE dataset available at the configured local data path.

Run training on Windows PowerShell:

```powershell
.venv\Scripts\python.exe -B -m experiments.cifake_cnn.training
```

Run the training tests:

```powershell
.venv\Scripts\python.exe -B -m pytest experiments\cifake_cnn\test_training.py -q
```

The training script supports configuration for image size, batch size, epochs, device, seed, and output directory. Dataset files and generated checkpoints are excluded from normal Git commits.

## Limitations

- Strong CIFAKE performance does not establish performance on unseen generators.
- Model C missed 947 of 2,400 AI-generated images in the reported GenImage sample.
- The reported 0.5 threshold is the evaluation setting, not a universally optimal threshold.
- Generator-level Model C comparisons require verified prediction-to-image alignment.
- A model prediction cannot prove an image's origin or intent.
- PRISM is experimental and should not be used as the sole basis for high-stakes decisions.
