# ColonScanAI

<img width="897" height="897" alt="image" src="https://github.com/user-attachments/assets/62cd4afd-f682-4ae0-afff-6265f1bad99d" />


ColonScanAI classifies colon tissue histopathology images as **benign** (`colon_n`) or **cancerous / adenocarcinoma** (`colon_aca`) using transfer learning on a pretrained ResNet18. It also trains a second, well-known architecture (DenseNet121 by default) under the exact same setup so the two can be compared side by side, and uses Grad-CAM to show which parts of each image drove the prediction.

> **Note:** This is a student/educational project. It is not a medical device and must not be used for diagnosis.

---

## How it works

1. **Data** – Images come from the LC25000 dataset (colon classes only). The `train_val` folder is split into train/validation sets (80/20, stratified by class, seeded for reproducibility). The `test` folder is held out and only used for the final evaluation.
2. **Augmentation** – Training images get random flips, 90° rotations and mild color jitter (to handle stain color differences between slides). Validation/test images are only resized to 224×224 and normalized with ImageNet statistics.
3. **Model** – ResNet18 pretrained on ImageNet. The whole backbone is frozen and the final layer is replaced with a new 2-class layer, so only that layer is trained.
4. **Comparison model** – A second torchvision model (`densenet121`, `resnet50`, `efficientnet_b0` or `mobilenet_v2`) gets the same treatment: ImageNet weights, frozen backbone, new 2-class head, same optimizer and learning rate. The only difference is the architecture.
5. **Training** – Adam optimizer, cross-entropy loss, 10 epochs. Weights and training history are saved so later runs can skip training.
6. **Evaluation** – On the test set: loss, accuracy, precision, recall, F1 and confusion matrices, with cancer treated as the positive class. **Recall is the key metric**, because every false negative is a missed cancer.
7. **Explainability** – Grad-CAM heatmaps on the same random test images for both models, using each model's last convolutional layer.

---

## Project structure

| File | What it does |
|------|--------------|
| `main.py` | Entry point. Loads data, builds both models, trains or loads saved weights, evaluates, plots and runs Grad-CAM. |
| `config.py` | Shared settings: data paths, classes, hyperparameters, device, comparison model choice, output paths. |
| `data.py` | File listing, stratified train/val split, `ColonCancerDataset`, and train/eval transforms. |
| `model.py` | Builds the ResNet18 transfer-learning model and the comparison models. |
| `train.py` | One-epoch training loop, evaluation loop, full training run and training-curve plotting. |
| `evaluate.py` | `ClinicalEvaluator`: classification report, precision/recall/F1 and confusion-matrix heatmap. |
| `gradcam.py` | Grad-CAM heatmap generation and overlay for single models. |
| `compare.py` | Side-by-side training, plots, evaluation, Grad-CAM and summary table for the two models. |
| `requirements.txt` | Python dependencies. |

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/CollinF777/ColonScanAI.git
cd ColonScanAI
```

### 2. Install dependencies

Python 3.9+ is recommended. Using a virtual environment is a good idea:

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) for much faster training. The code uses the GPU automatically when one is available and falls back to the CPU otherwise.

### 3. Get the dataset

Download and unzip the dataset from Kaggle: <https://www.kaggle.com/datasets/javaidahmadwani/lc25000>

At the top level of the project, make a folder called `data`. Move the dataset's `train_val` and `test` folders into it. Each one must contain `colon_aca/` and `colon_n/` subfolders. You can delete the lung cancer folders if you want to; if you leave them in they're ignored anyway.

```
ColonScanAI/
├── data/
│   ├── train_val/
│   │   ├── colon_aca/
│   │   └── colon_n/
│   └── test/
│       ├── colon_aca/
│       └── colon_n/
├── main.py
└── ...
```

All paths are relative, so run the scripts from the project's top-level folder.

---

## Usage

```bash
python main.py
```

- **First run:** both models are trained, then their weights are saved to `colon_cancer_model.pth` (ResNet18) and `colon_cancer_densenet121.pth` (comparison model). The training histories are saved as `training_history*.json`.
- **Later runs:** if saved weights exist, training is skipped and the saved weights are loaded.
- **Retraining:** set `RETRAIN = True` at the top of `main.py` after you change the model, data or hyperparameters.

### Outputs

Saved to `comparison_outputs/`:

- `training_curves_comparison.png`: loss and accuracy per epoch for both models
- `confusion_matrix_<model>.png` and `confusion_matrices_comparison.png`
- `gradcam_comparison.png`: Grad-CAM overlays on the same test images for both models
- `summary.txt`: a side-by-side metrics table (accuracy, precision, recall, F1, false negatives/positives, parameter count)

---

## Configuration

Everything is set in `config.py`:

| Setting | Default | Meaning |
|---------|---------|---------|
| `BATCH_SIZE` | `32` | Images per training batch |
| `NUM_EPOCHS` | `10` | Full passes over the training set |
| `LEARNING_RATE` | `1e-4` | Optimizer step size |
| `IMAGE_SIZE` | `224` | Images are resized to 224×224 (ResNet18's input size) |
| `VAL_FRAC` | `0.2` | Share of `train_val` held out for validation |
| `SEED` | `42` | Seed for a reproducible split and reproducible starting weights |
| `COMPARISON_MODEL` | `"densenet121"` | One of `densenet121`, `resnet50`, `efficientnet_b0`, `mobilenet_v2` |

---

## Team

| Member | Responsibility |
|--------|----------------|
| Collin | Project lead: config, model, training, comparison pipeline, `main.py`, PR reviews |
| Cameron | `data.py` and `README.md` |
| Yousif | `evaluate.py` and `gradcam.py` |

### Contributing

- Work on your own branch.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (e.g. `feat: add stratified split`, `fix: correct label order`).
- When you're done, open a pull request and Collin will review and approve it.

---

## Acknowledgements

- **Dataset:** LC25000, Borkowski et al., *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*, 2019.
- **Pretrained models:** [torchvision](https://pytorch.org/vision/stable/models.html) (ImageNet weights).
- **Grad-CAM:** [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam).
