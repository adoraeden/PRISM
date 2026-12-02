import os
import csv
import io
import time
import random
import shutil
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE = Path("/content/drive/MyDrive/PRISM-results")
MANIFESTS = BASE / "model_c_combined_dataset/manifests"
RUN_DIR = BASE / "model_c_colab_rerun"

CHECKPOINT_DIR = RUN_DIR / "checkpoints"
LOG_DIR = RUN_DIR / "logs"
CONFIG_DIR = RUN_DIR / "config"

for p in [CHECKPOINT_DIR, LOG_DIR, CONFIG_DIR]:
    p.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = MANIFESTS / "train.csv"
VAL_CSV = MANIFESTS / "validation.csv"

IMAGE_SIZE = 64
BATCH_SIZE = 64
MAX_EPOCHS = 20

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.01
PATIENCE = 5

# Save recovery checkpoints more frequently.
CHECKPOINT_EVERY = 100

SEED = 42

# Precomputed CPU normalization constants (H, W, C layout).
CHANNEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
CHANNEL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

DEVICE = torch.device("cuda")
assert torch.cuda.is_available(), "CUDA GPU is not available."

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True

print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. VERIFY DATASET FILES
# ============================================================

assert TRAIN_CSV.exists(), f"Training manifest missing: {TRAIN_CSV}"
assert VAL_CSV.exists(), f"Validation manifest missing: {VAL_CSV}"

print("Training manifest:", TRAIN_CSV)
print("Validation manifest:", VAL_CSV)


# ============================================================
# 3. DATASET
# ============================================================

class ManifestDataset(Dataset):

    def __init__(self, csv_path, training=False):
        self.training = training

        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        path = row["image_path"]
        label = int(row["label"])

        # Retry brief Google Drive/FUSE read hiccups, but never wait forever.
        image = None
        last_error = None
        for attempt in range(3):
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                break
            except OSError as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))

        if image is None:
            raise OSError(
                f"Could not read image after 3 attempts: {path}"
            ) from last_error

        # Training-only JPEG compression augmentation.
        if self.training and random.random() < 0.5:

            quality = random.randint(30, 90)

            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)

            with Image.open(buffer) as compressed:
                image = compressed.convert("RGB")

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        # Normalize in NumPy. This avoids allocating mean/std torch tensors
        # separately for every single image.
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - CHANNEL_MEAN) / CHANNEL_STD
        array = np.ascontiguousarray(array.transpose(2, 0, 1))
        tensor = torch.from_numpy(array)

        return tensor, torch.tensor(label, dtype=torch.float32)


train_dataset = ManifestDataset(TRAIN_CSV, training=True)
val_dataset = ManifestDataset(VAL_CSV, training=False)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ============================================================
# 4. MODEL C ARCHITECTURE
# ============================================================

class CifakeCNN(nn.Module):

    def __init__(self):

        super().__init__()

        channels = [3, 32, 64, 96, 128, 160]
        layers = []

        for i in range(5):

            in_ch = channels[i]
            out_ch = channels[i + 1]

            layers.extend([

                nn.Conv2d(
                    in_ch,
                    out_ch,
                    3,
                    stride=2,
                    padding=1
                ),

                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(
                    out_ch,
                    out_ch,
                    3,
                    stride=1,
                    padding=1
                ),

                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ])

        self.features = nn.Sequential(*layers)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(160, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)

        return self.classifier(x).squeeze(1)


model = CifakeCNN().to(DEVICE, memory_format=torch.channels_last)

parameter_count = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", f"{parameter_count:,}")

assert parameter_count == 889633, (
    "Architecture parameter count mismatch!"
)


# ============================================================
# 5. GPU FORWARD/BACKWARD SMOKE TEST
# ============================================================

test_x = torch.randn(
    8, 3, IMAGE_SIZE, IMAGE_SIZE,
    device=DEVICE
)

test_y = torch.zeros(8, device=DEVICE)

test_logits = model(test_x)

test_loss = nn.BCEWithLogitsLoss()(
    test_logits,
    test_y
)

test_loss.backward()

model.zero_grad(set_to_none=True)

del test_x, test_y, test_logits, test_loss

torch.cuda.empty_cache()

print("GPU forward/backward test passed.")


# ============================================================
# 6. DATALOADER HELPERS
# ============================================================

def seed_worker(worker_id):

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    persistent_workers=False
)


# ============================================================
# 7. OPTIMIZER, LOSS AND CHECKPOINT PATHS
# ============================================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scaler = torch.amp.GradScaler("cuda")

LATEST_PATH = CHECKPOINT_DIR / "latest_checkpoint.pt"
BEST_PATH = CHECKPOINT_DIR / "best_model.pt"

HISTORY_PATH = LOG_DIR / "training_history.csv"

BACKUP_PATH = (
    CHECKPOINT_DIR / "recovery_backup_batch500.pt"
)


# ============================================================
# 8. BACK UP EXISTING CHECKPOINT
# ============================================================

if LATEST_PATH.exists() and not BACKUP_PATH.exists():

    shutil.copy2(
        LATEST_PATH,
        BACKUP_PATH
    )

    print("Recovery backup created:", BACKUP_PATH)

elif BACKUP_PATH.exists():

    print("Existing recovery backup preserved.")

else:

    print("No previous checkpoint found. Starting fresh.")


# ============================================================
# 9. CHECKPOINT MANAGEMENT AND RESUMING
# ============================================================

start_epoch = 0
resume_batch = 0

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []


def save_checkpoint(
    epoch,
    batch_number,
    best_loss,
    patience_count
):

    checkpoint = {

        "epoch": epoch,
        "batch_number": batch_number,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "best_val_loss": best_loss,

        "epochs_without_improvement": patience_count,

        "history": history,

        "architecture": "CifakeCNN",

        "parameter_count": parameter_count,

        "seed": SEED
    }

    temp_path = CHECKPOINT_DIR / "checkpoint_temp.pt"

    torch.save(checkpoint, temp_path)

    os.replace(temp_path, LATEST_PATH)


# Resume from the latest checkpoint.
if LATEST_PATH.exists():

    print("\nExisting checkpoint found. Resuming...")

    saved = torch.load(
        LATEST_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        saved["model_state_dict"]
    )

    optimizer.load_state_dict(
        saved["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        saved["scaler_state_dict"]
    )

    start_epoch = int(saved["epoch"])

    resume_batch = int(
        saved.get("batch_number", 0)
    )

    best_val_loss = saved["best_val_loss"]

    epochs_without_improvement = (
        saved["epochs_without_improvement"]
    )

    history = saved.get("history", [])

    print("Recovered epoch:", start_epoch + 1)
    print("Recovered batch:", resume_batch)
    print("Best validation loss:", best_val_loss)

    assert 0 <= start_epoch < MAX_EPOCHS or (
        start_epoch == MAX_EPOCHS
    ), "Invalid checkpoint epoch."

else:

    print("\nNo checkpoint found. Starting new training.")

    save_checkpoint(
        0,
        0,
        best_val_loss,
        0
    )


# ============================================================
# 10. VALIDATION
# ============================================================

def run_validation():

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total = 0

    tp = fp = tn = fn = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(
                DEVICE,
                non_blocking=True,
                memory_format=torch.channels_last
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.amp.autocast(
                "cuda",
                dtype=torch.float16
            ):

                logits = model(images)

                loss = criterion(
                    logits,
                    labels
                )

            predictions = (logits >= 0).float()

            total_loss += (
                loss.item() * labels.size(0)
            )

            total_correct += (
                (predictions == labels).sum().item()
            )

            total += labels.size(0)

            tp += (
                ((predictions == 1) & (labels == 1))
                .sum().item()
            )

            tn += (
                ((predictions == 0) & (labels == 0))
                .sum().item()
            )

            fp += (
                ((predictions == 1) & (labels == 0))
                .sum().item()
            )

            fn += (
                ((predictions == 0) & (labels == 1))
                .sum().item()
            )

    precision = tp / max(tp + fp, 1)

    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    return {

        "loss": total_loss / total,

        "accuracy": total_correct / total,

        "precision": precision,

        "recall": recall,

        "f1": f1
    }


# ============================================================
# 11. TRAINING
# ============================================================

print("\nStarting Model C training...")

print("Maximum epochs:", MAX_EPOCHS)

print("Checkpoint interval:", CHECKPOINT_EVERY, "batches")

training_start = time.time()

stop_training = False


for epoch in range(start_epoch, MAX_EPOCHS):

    model.train()

    epoch_loss = 0.0
    correct = 0
    total = 0

    epoch_start = time.time()

    print(
        f"\n========== EPOCH {epoch + 1}/{MAX_EPOCHS} ==========",
        flush=True
    )

    # Recreate the exact deterministic shuffle order for this epoch.
    epoch_generator = torch.Generator()
    epoch_generator.manual_seed(SEED + epoch)

    # DataLoader's iterator consumes one generator value for its worker base
    # seed before RandomSampler creates the shuffle. Consume that same value
    # so the permutation matches the original shuffle=True loader.
    torch.empty((), dtype=torch.int64).random_(generator=epoch_generator)
    epoch_indices = torch.randperm(
        len(train_dataset),
        generator=epoch_generator
    ).tolist()

    # Skip saved samples BEFORE Dataset.__getitem__ runs. This is the key
    # recovery fix: the first 500 batches are no longer read from Google Drive.
    batch_to_skip = resume_batch if epoch == start_epoch else 0
    samples_to_skip = min(batch_to_skip * BATCH_SIZE, len(train_dataset))
    remaining_indices = epoch_indices[samples_to_skip:]

    epoch_subset = Subset(train_dataset, remaining_indices)
    epoch_loader = DataLoader(
        epoch_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False
    )

    total_batches = (len(train_dataset) + BATCH_SIZE - 1) // BATCH_SIZE

    if batch_to_skip:
        print(
            f"Recovery: skipped {batch_to_skip} batches "
            f"({samples_to_skip:,} sample indices) without opening their images.",
            flush=True
        )

    print(
        f"Training will continue from batch {batch_to_skip + 1}/{total_batches}.",
        flush=True
    )

    # Use an explicit iterator so Colab prints BEFORE waiting on a Drive read.
    epoch_iterator = iter(epoch_loader)

    for batch_idx in range(batch_to_skip + 1, total_batches + 1):

        if batch_idx == batch_to_skip + 1 or batch_idx % 10 == 0:
            print(f"Loading batch {batch_idx}/{total_batches}...", flush=True)

        images, labels = next(epoch_iterator)

        images = images.to(
            DEVICE,
            non_blocking=True,
            memory_format=torch.channels_last
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            "cuda",
            dtype=torch.float16
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        epoch_loss += (
            loss.item() * labels.size(0)
        )

        correct += (
            (
                (logits.detach() >= 0).float()
                == labels
            ).sum().item()
        )

        total += labels.size(0)

        # Progress reporting.
        if batch_idx % 50 == 0:

            print(
                f"Batch {batch_idx}/{total_batches}"
                f" | Loss: {loss.item():.4f}",
                flush=True
            )

        # Frequent recovery checkpoints.
        if batch_idx % CHECKPOINT_EVERY == 0:

            save_checkpoint(
                epoch,
                batch_idx,
                best_val_loss,
                epochs_without_improvement
            )

            print(
                "Checkpoint saved.",
                flush=True
            )

    # Safety check against an empty resumed epoch.
    if total == 0:

        raise RuntimeError(
            "No training batches were processed in this epoch."
        )

    train_loss = epoch_loss / total

    train_accuracy = correct / total

    # Full validation set evaluation.
    metrics = run_validation()

    elapsed = time.time() - epoch_start

    # Identify whether the training metrics cover a full epoch.
    train_metric_scope = (
        "remaining_batches_only"
        if batch_to_skip > 0
        else "full_epoch"
    )

    record = {

        "epoch": epoch + 1,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "train_metric_scope": train_metric_scope,

        "val_loss": metrics["loss"],

        "val_accuracy": metrics["accuracy"],

        "precision": metrics["precision"],

        "recall": metrics["recall"],

        "f1": metrics["f1"],

        "seconds": elapsed
    }

    history.append(record)

    print("\nEPOCH RESULTS")

    for key, value in record.items():

        if isinstance(value, float):

            print(f"{key}: {value:.5f}")

        else:

            print(f"{key}: {value}")

    # Write training history to Drive.
    with open(
        HISTORY_PATH,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=record.keys()
        )

        writer.writeheader()

        writer.writerows(history)

    # Save the best validation checkpoint.
    if metrics["loss"] < best_val_loss:

        best_val_loss = metrics["loss"]

        epochs_without_improvement = 0

        torch.save(
            {

                "model_state_dict": model.state_dict(),

                "epoch": epoch + 1,

                "val_loss": best_val_loss,

                "parameter_count": parameter_count

            },
            BEST_PATH
        )

        print("New best model saved.")

    else:

        epochs_without_improvement += 1

    # Completed epoch: next resume starts at the following epoch.
    save_checkpoint(
        epoch + 1,
        0,
        best_val_loss,
        epochs_without_improvement
    )

    print("Epoch checkpoint saved to Google Drive.")

    print("Best validation loss:", best_val_loss)

    # Early stopping.
    if epochs_without_improvement >= PATIENCE:

        print(
            "Early stopping: validation loss did not improve."
        )

        break


# ============================================================
# 12. TRAINING FINISHED
# ============================================================

print("\nTRAINING LOOP FINISHED.")

print(
    "Total runtime:",
    round(
        (time.time() - training_start) / 60,
        2
    ),
    "minutes"
)

print("Latest checkpoint:", LATEST_PATH)

print("Best model:", BEST_PATH)

print("History:", HISTORY_PATH)

print("Recovery backup:", BACKUP_PATH)
