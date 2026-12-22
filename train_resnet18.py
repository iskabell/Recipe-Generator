"""
Train a ResNet-18 ingredient classifier on the cleaned dataset.

Expects:  <DATA_DIR>/<ingredient>/<image>.jpg
          (optional) <DATA_DIR>/metadata.csv with columns filepath, split, source

Install:  pip install torch torchvision tqdm pandas
Run:      python train_resnet18.py   (from the repo root)

Outputs (files are prefixed with RUN_NAME so runs never overwrite each other):
    models/<RUN_NAME>_best.pt           best weights (by validation accuracy)
    models/<RUN_NAME>_class_names.json  index -> ingredient name mapping
    models/<RUN_NAME>_results.txt       config, per-epoch log, final scores, confusions
    models/<RUN_NAME>_per_class.csv     test accuracy per ingredient (worst first)
"""

import json
import os
import random
from collections import defaultdict

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm

# ---------- CONFIG ----------
RUN_NAME = "hf_grouped"              # change for every experiment, e.g. "merged_capped"
DATA_DIR = "data/merged"         # "data/merged" for the merged dataset
USE_METADATA_SPLITS = True        # use the split column in metadata.csv if present
MODEL_DIR = "models"
BATCH_SIZE = 32
HEAD_EPOCHS = 5         # phase 1: train only the new final layer
FINETUNE_EPOCHS = 10    # phase 2: fine-tune the whole network
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
VAL_FRAC = 0.15
TEST_FRAC = 0.15
SEED = 42
NUM_WORKERS = 2
# ----------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

LOG_PATH = os.path.join(MODEL_DIR, f"{RUN_NAME}_results.txt")


def log(msg=""):
    """Print to the terminal and append to the results file."""
    print(msg)
    with open(LOG_PATH, "a") as f:
        f.write(str(msg) + "\n")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():   # Apple Silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


def stratified_split(targets, val_frac, test_frac, seed):
    """Split indices so every ingredient appears in train, val and test."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for idx, t in enumerate(targets):
        by_class[t].append(idx)

    train, val, test = [], [], []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n = len(idxs)
        n_val = max(1, round(n * val_frac))
        n_test = max(1, round(n * test_frac))
        val += idxs[:n_val]
        test += idxs[n_val:n_val + n_test]
        train += idxs[n_val + n_test:]
    return train, val, test


def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, top5_correct, total = 0.0, 0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            k = min(5, outputs.size(1))
            top5 = outputs.topk(k, dim=1).indices
            top5_correct += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total, top5_correct / total


def collect_predictions(model, loader, device):
    """Return true labels, top-1 predictions and top-5 hits, in loader order."""
    model.eval()
    y_true, y_pred, top5_ok = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="test", leave=False):
            outputs = model(images.to(device)).cpu()
            k = min(5, outputs.size(1))
            top5 = outputs.topk(k, dim=1).indices
            y_true += labels.tolist()
            y_pred += outputs.argmax(1).tolist()
            top5_ok += (top5 == labels.unsqueeze(1)).any(dim=1).tolist()
    return y_true, y_pred, top5_ok


def report_errors(y_true, y_pred, top5_ok, class_names, paths, meta):
    """Per-class accuracy, most common confusions and (if available) per-source scores."""
    df = pd.DataFrame({
        "true": [class_names[i] for i in y_true],
        "pred": [class_names[i] for i in y_pred],
        "correct": [a == b for a, b in zip(y_true, y_pred)],
        "top5": top5_ok,
        "path": paths,
    })

    log(f"\nTEST  top-1 acc: {df['correct'].mean():.3f} | top-5 acc: {df['top5'].mean():.3f}"
        f"  ({len(df)} images)")

    # Per source (only when metadata.csv has a source column)
    if meta is not None and "source" in meta.columns:
        source_of = dict(zip(meta["filepath"], meta["source"]))
        df["source"] = [source_of.get(os.path.relpath(p, DATA_DIR).replace(os.sep, "/"))
                        for p in df["path"]]
        by_source = df.groupby("source").agg(
            images=("correct", "size"), top1=("correct", "mean"), top5=("top5", "mean"))
        log("\nTest accuracy by source:\n" + by_source.round(3).to_string())

    # Per class
    per_class = (df.groupby("true")
                   .agg(n_test=("correct", "size"), top1=("correct", "mean"), top5=("top5", "mean"))
                   .sort_values(["top1", "top5", "n_test"]))
    per_class.round(3).to_csv(os.path.join(MODEL_DIR, f"{RUN_NAME}_per_class.csv"))

    zero = int((per_class["top1"] == 0).sum())
    perfect = int((per_class["top1"] == 1).sum())
    log(f"\nClasses with 0% top-1 on test: {zero} of {len(per_class)}")
    log(f"Classes with 100% top-1 on test: {perfect} of {len(per_class)}")
    log("\n20 worst classes (top-1 / top-5 / n test images):\n"
        + per_class.head(20).round(2).to_string())

    # Most frequent mistakes: true class -> what the model said instead
    wrong = df[~df["correct"]]
    if len(wrong):
        confusions = (wrong.groupby(["true", "pred"]).size()
                           .sort_values(ascending=False).head(25))
        log("\nMost common confusions (true -> predicted : count):")
        for (t, p), n in confusions.items():
            log(f"  {t} -> {p} : {n}")
    log(f"\nFull per-class table: {os.path.join(MODEL_DIR, RUN_NAME + '_per_class.csv')}")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    open(LOG_PATH, "w").close()   # start a fresh results file for this run

    torch.manual_seed(SEED)
    random.seed(SEED)
    device = get_device()
    log(f"Run: {RUN_NAME} | data: {DATA_DIR} | device: {device}")
    log(f"Epochs: head {HEAD_EPOCHS} + finetune {FINETUNE_EPOCHS} | batch {BATCH_SIZE} | "
        f"lr {HEAD_LR}/{FINETUNE_LR} | seed {SEED}")

    # Augmentation for training only; plain resize/normalize for val/test
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Two views of the same folder so train/eval can use different transforms
    train_full = datasets.ImageFolder(DATA_DIR, transform=train_tf)
    eval_full = datasets.ImageFolder(DATA_DIR, transform=eval_tf)
    class_names = train_full.classes
    num_classes = len(class_names)

    meta_path = os.path.join(DATA_DIR, "metadata.csv")
    meta = pd.read_csv(meta_path) if os.path.exists(meta_path) else None
    if USE_METADATA_SPLITS and meta is not None and "split" in meta.columns:
        path_to_idx = {
            os.path.relpath(p, DATA_DIR).replace(os.sep, "/"): i
            for i, (p, _) in enumerate(train_full.samples)
        }

        def idx_for(split):
            return [path_to_idx[p] for p in meta.loc[meta["split"] == split, "filepath"]
                    if p in path_to_idx]

        train_idx, val_idx, test_idx = idx_for("train"), idx_for("val"), idx_for("test")
        log("Using train/val/test splits from metadata.csv")
    else:
        train_idx, val_idx, test_idx = stratified_split(
            train_full.targets, VAL_FRAC, TEST_FRAC, SEED
        )
        log("Using a random stratified train/val/test split")
    log(f"{num_classes} classes | train {len(train_idx)} | "
        f"val {len(val_idx)} | test {len(test_idx)}\n")

    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(Subset(eval_full, val_idx), batch_size=BATCH_SIZE,
                            num_workers=NUM_WORKERS)
    test_loader = DataLoader(Subset(eval_full, test_idx), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS)

    # Pretrained ResNet-18 with a new final layer sized for our ingredients
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    with open(os.path.join(MODEL_DIR, f"{RUN_NAME}_class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)
    best_path = os.path.join(MODEL_DIR, f"{RUN_NAME}_best.pt")
    best_val, best_epoch = 0.0, ""

    def train_phase(name, epochs, optimizer, scheduler=None):
        nonlocal best_val, best_epoch
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc, _ = run_epoch(model, train_loader, criterion, device,
                                           optimizer, desc=f"{name} {epoch}/{epochs}")
            va_loss, va_acc, va_top5 = run_epoch(model, val_loader, criterion, device)
            if scheduler:
                scheduler.step()
            saved = ""
            if va_acc > best_val:
                best_val = va_acc
                best_epoch = f"{name} {epoch}/{epochs}"
                torch.save(model.state_dict(), best_path)
                saved = "  <- saved"
            log(f"[{name} {epoch:2d}/{epochs}] train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                f"val loss {va_loss:.3f} acc {va_acc:.3f} top5 {va_top5:.3f}{saved}")

    # Phase 1: freeze the backbone, train only the new final layer
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.fc.parameters(), lr=HEAD_LR)
    train_phase("head", HEAD_EPOCHS, opt)

    # Phase 2: unfreeze everything and fine-tune with a smaller learning rate
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINETUNE_EPOCHS)
    train_phase("finetune", FINETUNE_EPOCHS, opt, sched)

    # Final, one-time evaluation on the held-out test set using the best weights
    model.load_state_dict(torch.load(best_path, map_location=device))
    log(f"\nBest val acc: {best_val:.3f} (at {best_epoch})")
    y_true, y_pred, top5_ok = collect_predictions(model, test_loader, device)
    test_paths = [eval_full.samples[i][0] for i in test_idx]
    report_errors(y_true, y_pred, top5_ok, class_names, test_paths, meta)


if __name__ == "__main__":
    main()