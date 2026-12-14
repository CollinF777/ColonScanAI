import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import json

import config
from data import ColonCancerDataset, build_file_list, train_val_split, train_transform, eval_transform
from model import build_model, build_comparison_model, COMPARISON_NAMES
from compare import (run_training_side_by_side, plot_training_curves_side_by_side, evaluate_side_by_side, plot_confusion_matrices_side_by_side, show_gradcam_side_by_side, print_summary)

# False = reuse saved model (skip training), True = retrain from scratch (do this after you change the model, data, or anything like that)
RETRAIN = False
# Saved so training curves can be re-plotted without retraining
HISTORY_PATH = "./training_history.json"
def comparison_history_path(arch):
    return f"./training_history_{arch}.json"

def main():
    print(f"Using device: {config.DEVICE}")
    random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    '''
    This is where we handle the data
    Train and validation come from one folder and get split here
    The test set is in its own folder and isnt ever used for training
    '''
    trainval_paths, trainval_labels = build_file_list(config.TRAINVAL_DIR, config.CLASSES)

    train_paths, train_labels, val_paths, val_labels = train_val_split(trainval_paths, trainval_labels, config.VAL_FRAC)
    test_paths, test_labels = build_file_list(config.TEST_DIR, config.CLASSES)
    print(f"Set sizes | Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

    train_ds = ColonCancerDataset(train_paths, train_labels, train_transform)
    val_ds = ColonCancerDataset(val_paths, val_labels, eval_transform)
    test_ds = ColonCancerDataset(test_paths, test_labels, eval_transform)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=True)

    '''
    This is where we handle the model
    We now have multiple, the ResNet18 transfer learning model and other already existing models to compare against (set up in config) 
    If the model has already been trained then we just use that unless otherwise specified since 
    it takes a pretty long time to train
    '''
    criterion = nn.CrossEntropyLoss()

    # fixed seed before each build so starting weights are the same for each run for repeatability
    torch.manual_seed(config.SEED)
    ours = build_model(num_classes=len(config.CLASSES), freeze_backbone=True)

    # target_layer is the layer the grad cam will look at, we use the last convolutional layers of each model
    runs = {
        "ResNet18 (ours)": {
            "model": ours,
            "optimizer": optim.Adam(ours.parameters(), lr=config.LEARNING_RATE),
            "target_layer": ours.layer4[-1],
            "weights_path": config.MODEL_SAVE_PATH,
            "history_path": HISTORY_PATH,
        },
    }
    for arch in config.COMPARISON_MODELS:
        torch.manual_seed(config.SEED)
        other, other_head_params, other_target_layer = build_comparison_model(arch, num_classes=len(config.CLASSES))
        runs[COMPARISON_NAMES[arch]] = {
            "model": other,
            # same optimizer and learning rates as ours, only the new final layer is gonna train
            "optimizer": optim.Adam(other_head_params, lr=config.LEARNING_RATE),
            "target_layer": other_target_layer,
            "weights_path": config.comparison_weights_path(arch),
            "history_path": comparison_history_path(arch),
        }

    histories, to_train = {}, {}
    for name, run in runs.items():
        if os.path.exists(run["weights_path"]) and not RETRAIN:
            print(f"Found {run['weights_path']}, loading saved weights for {name} (training skipped).")
            run["model"].load_state_dict(torch.load(run["weights_path"], map_location=config.DEVICE))
            histories[name] = None
            if os.path.exists(run["history_path"]):
                with open(run["history_path"]) as f:
                    histories[name] = json.load(f)
        else:
            to_train[name] = run

    if to_train:
        new_histories = run_training_side_by_side(to_train, train_loader, val_loader, criterion, config.NUM_EPOCHS)
        for name, history in new_histories.items():
            histories[name] = history
            # save weights and history so you dont need to train every time
            torch.save(runs[name]["model"].state_dict(), runs[name]["weights_path"])
            print(f"Model saved to {runs[name]['weights_path']}")
            with open(runs[name]["history_path"], "w") as f:
                json.dump(history, f)

    # Keep order the same so our run is always on the left
    histories = {name: histories[name] for name in runs}
    plot_training_curves_side_by_side(histories)

    # Final test eval for both, printed side by side. pos_label defaults to 1 so recall is cancer recall
    results = evaluate_side_by_side(runs, test_loader, criterion)
    plot_confusion_matrices_side_by_side(results)

    # Grad cam with same random test images for both
    print("\nGenerating Grad-CAM visuals")
    show_gradcam_side_by_side(runs, test_paths, test_labels, num_samples=3)

    # Prints summary table
    print_summary(results)

if __name__ == '__main__':
    main()