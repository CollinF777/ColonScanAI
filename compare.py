import io
import os
import random
import re
import textwrap
from contextlib import redirect_stdout

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from PIL import Image
from pytorch_grad_cam.utils.image import show_cam_on_image

from config import DEVICE, IMAGE_SIZE, CLASSES, OUTPUT_DIR
from data import eval_transform
from evaluate import ClinicalEvaluator
from gradcam import build_gradcam
from train import train_one_epoch, evaluate

# This is just how far apart each text will be printed
COL_WIDTH = 58

# takes names and converts it to lowercase strings for a file name
def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

# general method for saving and showing all figures from the models
def _save_and_show(filename, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.show()

################### Training (theres gotta be a more standard way to show this is a section) ####################

'''
trains each model one epoch at a time and prints one row per epoch
runs contains the models being trained and their configs
train_loader provides batchers of training images and labels
val_loader provides batchers of validation images and labels
criterion is our loss function used to measure prediction errors
num_epochs is how many times the models will go through the training dataset
'''
def run_training_side_by_side(runs, train_loader, val_loader, criterion, num_epochs):
    names = list(runs)
    histories = {n: {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []} for n in names}

    # quick note since I know h:>9 is a bit strange but the > just makes the text right aligned and 9 gives it a width of 9 characters
    sub_headers = "".join(f"{h:>9}" for h in ("trn loss", "trn acc", "val loss", "val acc"))
    cell_width = len(sub_headers)
    print("\n" + "Epoch | " + " | ".join(n.center(cell_width) for n in names))
    print("       | " + " | ".join(sub_headers for _ in names))
    print("-------+-" + "-+-".join("-" * cell_width for _ in names))

    for epoch in range(num_epochs):
        row = f"{epoch + 1:>3}/{num_epochs:<3}"
        for name in names:
            run = runs[name]
            train_loss, train_acc = train_one_epoch(run["model"], train_loader, criterion, run["optimizer"])
            val_loss, val_acc, _, _ = evaluate(run["model"], val_loader, criterion)

            h = histories[name]
            h["train_loss"].append(train_loss)
            h["train_acc"].append(train_acc)
            h["val_loss"].append(val_loss)
            h["val_acc"].append(val_acc)

            row += " | " + "".join(f"{v:>9.3f}" for v in (train_loss, train_acc, val_loss, val_acc))
        print(row, flush=True)

    return histories

'''
One column per model, loss is on the top row and accuracy is on the bottom row
y axes are shared across each row so the two models are on the same scale
'''
def plot_training_curves_side_by_side(histories, save_dir=OUTPUT_DIR):
    names = list(histories)
    fig, axes = plt.subplots(2, len(names), figsize=(6 * len(names), 8), sharey="row", squeeze=False)

    for col, name in enumerate(names):
        history = histories[name]
        loss_ax, acc_ax = axes[0][col], axes[1][col]
        loss_ax.set_title(name)

        if history is None:
            # this is for if a model is saved but no training history with it
            for ax in (loss_ax, acc_ax):
                ax.text(0.5, 0.5, "no saved training history", ha="center", va="center", transform=ax.transAxes)
            continue

        loss_ax.plot(history["train_loss"], label="Train")
        loss_ax.plot(history["val_loss"], label="Val")
        loss_ax.set_ylabel("Loss")
        loss_ax.legend()

        acc_ax.plot(history["train_acc"], label="Train")
        acc_ax.plot(history["val_acc"], label="Val")
        acc_ax.set_ylabel("Accuracy")
        acc_ax.set_xlabel("Epoch")
        acc_ax.legend()

    plt.tight_layout()
    _save_and_show("training_curves_comparison.png", save_dir)

################### Test Evaluation ####################

# Prints a dict of {title: multi line text} next to each other
def _print_columns(texts):
    # 3+ columns would be ~180 characters wide, so past 2 models we stack them instead
    if len(texts) > 2:
        for title, text in texts.items():
            print(f"--- {title} ---")
            print(text)
        return
    wrapped = {}
    for title, text in texts.items():
        lines = []
        for line in text.splitlines():
            # this just breaks long sentences up to prevent text going into other columns
            lines.extend(textwrap.wrap(line, COL_WIDTH) or [""])
        '''
        This stores the wrapped lines into a dict
        example:
            wrapped = {
                "ResNet18": [
                    "Epoch 1",
                    "Loss: 0.45",
                    "Accuracy: 85%"
                ],
                "DenseNet121": [
                    "Epoch 1",
                    "Loss: 0.35",
                    "Accuracy: 90%"
                ]
            }
        '''
        wrapped[title] = lines

    # finds the tallest column so each column lines up properly
    height = max(len(lines) for lines in wrapped.values())
    # This prints the titles
    print(" | ".join(t.center(COL_WIDTH) for t in wrapped))
    print("-+-".join("-" * COL_WIDTH for _ in wrapped))
    for i in range(height):
        print(" | ".join((lines[i] if i < len(lines) else "").ljust(COL_WIDTH) for lines in wrapped.values()))

# runs the test set through each model and prints their classification reports side by side
def evaluate_side_by_side(runs, test_loader, criterion, save_dir=OUTPUT_DIR):
    results, texts = {}, {}

    # this just loops through each model
    for name, run in runs.items():
        # gets and evaluates the model
        model = run["model"]
        test_loss, test_acc, preds, true_labels = evaluate(model, test_loader, criterion)

        # This stores the text being output since print_clinical_metrics is already printing to terminal, so instead its saved in here
        buffer = io.StringIO()
        # This redirects all of the current stdout to our buffer
        with redirect_stdout(buffer):
            metrics = ClinicalEvaluator().print_clinical_metrics(
                true_labels, preds, CLASSES,
                title=f"Confusion Matrix - {name}",
                save_path=os.path.join(save_dir, f"confusion_matrix_{_slug(name)}.png"),
                show=False, print_caution=False
            )

        texts[name] = f"Test loss: {test_loss:.4f}   Test accuracy: {test_acc:.4f}\n\n" + buffer.getvalue()

        cm = metrics["confusion_matrix"]
        results[name] = {
            "test_loss": test_loss,
            "test_acc": test_acc,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "confusion_matrix": cm,
            "false_negatives": int(cm[1][0]),
            "false_positives": int(cm[0][1]),
            "total_params": sum(p.numel() for p in model.parameters()),
        }

    print("\n" + "=" * 20 + " TEST RESULTS SIDE BY SIDE " + "=" * 20 + "\n")
    _print_columns(texts)
    print("\nCaution: Recall is the most important here. Every false negative is a cancerous sample the model called benign.\n")
    return results

# Puts the confusion matrices side by side for viewing purposes
def plot_confusion_matrices_side_by_side(results, save_dir=OUTPUT_DIR):
    names = list(results)
    # same color scale on every heatmap so the shades can actually be compared
    vmax = max(r["confusion_matrix"].max() for r in results.values())

    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 5), squeeze=False)
    for ax, name in zip(axes[0], names):
        sns.heatmap(results[name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", vmin=0, vmax=vmax, xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(f"Confusion Matrix - {name}")

    plt.tight_layout()
    _save_and_show("confusion_matrices_comparison.png", save_dir)

################### GradCAM ####################

# Displays original image and then one gradcam per model
def show_gradcam_side_by_side(runs, test_paths, test_labels, num_samples=3, save_dir=OUTPUT_DIR):
    names = list(runs)
    cams = {name: build_gradcam(run["model"], run.get("target_layer")) for name, run in runs.items()}

    num_samples = min(num_samples, len(test_paths))
    sample_indices = random.sample(range(len(test_paths)), num_samples)

    fig, axes = plt.subplots(num_samples, 1 + len(names), figsize=(4.5 * (1 + len(names)), 4.5 * num_samples), squeeze=False)

    for row, idx in enumerate(sample_indices):
        image = Image.open(test_paths[idx]).convert("RGB")
        rgb_image = np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0

        axes[row][0].imshow(rgb_image)
        axes[row][0].set_title(f"Original (true: {CLASSES[test_labels[idx]]})")

        for col, name in enumerate(names, start=1):
            model = runs[name]["model"]
            model.eval()

            input_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
            # needed foro the frozen ResNet backbone
            input_tensor.requires_grad_(True)
            grayscale_cam = cams[name](input_tensor=input_tensor, targets=None)[0, :]
            overlay = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

            with torch.no_grad():
                scores = model(input_tensor)
            pred_idx = scores.argmax(dim=1).item()
            confidence = torch.softmax(scores, dim=1)[0, pred_idx].item()

            axes[row][col].imshow(overlay)
            # Green title = correct prediction, red = wrong
            axes[row][col].set_title(f"{name}\npred: {CLASSES[pred_idx]} ({confidence:.1%})", color="green" if pred_idx == test_labels[idx] else "red")

    for ax in axes.flatten():
        ax.axis("off")

    plt.tight_layout()
    _save_and_show("gradcam_comparison.png", save_dir)

# Summary table: one column per model, then the difference of every other model vs ours
def print_summary(results, save_dir=OUTPUT_DIR):
    names = list(results)
    ours_name, others = names[0], names[1:]

    rows = [
        ("Test loss", "test_loss", ".4f"),
        ("Test accuracy", "test_acc", ".4f"),
        ("Precision (cancer)", "precision", ".4f"),
        ("Recall (cancer)", "recall", ".4f"),
        ("F1 score (cancer)", "f1", ".4f"),
        ("False negatives (missed cancer)", "false_negatives", "d"),
        ("False positives (false alarms)", "false_positives", "d"),
        ("Total parameters", "total_params", "d"),
    ]

    label_w, col_w = 34, 18
    diff_names = [f"{n} - ours" for n in others]
    header = f"{'Metric':<{label_w}}" + "".join(f"{n:>{col_w}}" for n in names) + " |" + "".join(f"{d:>{col_w + 6}}" for d in diff_names)
    lines = ["SUMMARY", header, "-" * len(header)]
    for label, key, fmt in rows:
        line = f"{label:<{label_w}}" + "".join(f"{results[n][key]:>{col_w}{fmt}}" for n in names) + " |"
        for other in others:
            diff = results[other][key] - results[ours_name][key]
            line += f"{diff:>+{col_w + 6}{fmt}}"
        lines.append(line)
    lines.append("")
    lines.append(f"Difference columns are (model - {ours_name}). For loss, false negatives and false positives lower is better.")

    summary = "\n".join(lines)
    print("\n" + summary)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "summary.txt")
    with open(path, "w") as f:
        f.write(summary + "\n")
    print(f"\nSaved {path}")