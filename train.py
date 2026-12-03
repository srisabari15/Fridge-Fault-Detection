import json
import os
import pickle
import sys
import time

# Prevent protobuf and TensorFlow library conflict with Hugging Face transformers
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset
try:
    from transformers.models.patchtst.configuration_patchtst import PatchTSTConfig
    from transformers.models.patchtst.modeling_patchtst import PatchTSTForClassification
except ImportError:
    from transformers import PatchTSTConfig, PatchTSTForClassification

from features import (
    DATASET_PATH,
    FUTURE_STEP,
    METADATA_COLS,
    MODEL_SAVE_DIR,
    STRIDE,
    WINDOW_SIZE,
    add_thermodynamic_features,
    create_labeled_windows,
)

# =========================
# CONFIGURATION
# =========================
USE_HF_PRETRAINED = True
HF_PRETRAINED_MODEL_ID = "ibm-granite/granite-timeseries-patchtst"

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 5e-4  # Optimized for pre-trained fine-tuning

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FaultDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_optimized_dataframe(csv_path: str) -> pd.DataFrame:
    """Load only needed columns and downcast numerics to float32/int32 to halve RAM usage."""
    all_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    drop_on_read = METADATA_COLS - {"run_id", "fault"}
    use_cols = [c for c in all_cols if c not in drop_on_read]

    dtype_map = {}
    for col in use_cols:
        if col == "fault":
            dtype_map[col] = "string"
        elif col == "run_id":
            dtype_map[col] = "int32"
        else:
            dtype_map[col] = "float32"

    return pd.read_csv(csv_path, usecols=use_cols, dtype=dtype_map)


def build_run_windows(dataframe: pd.DataFrame, feature_cols: list, target_col: str):
    """Vectorized sliding-window extraction isolated per run_id."""
    X_chunks, y_chunks = [], []
    for _, group in dataframe.groupby("run_id", sort=False):
        data_vals = group[feature_cols].to_numpy(dtype=np.float32, copy=False)
        target_vals = group[target_col].to_numpy(dtype=np.int64, copy=False)
        x_run, y_run = create_labeled_windows(data_vals, target_vals, WINDOW_SIZE, STRIDE)
        if len(x_run) > 0:
            X_chunks.append(x_run)
            y_chunks.append(y_run)

    return np.concatenate(X_chunks, axis=0), np.concatenate(y_chunks, axis=0)


def main():
    print(f"Using Compute Device: {DEVICE}", flush=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    # =========================
    # LOAD & PREPARE DATASET
    # =========================
    print("Loading dataset...", flush=True)
    start_time = time.time()
    df = load_optimized_dataframe(DATASET_PATH)
    print(f"Dataset loaded in {time.time() - start_time:.2f}s. Shape: {df.shape}", flush=True)

    # Encode classes
    le = LabelEncoder()
    df["fault_encoded"] = le.fit_transform(df["fault"]).astype(np.int32)
    num_classes = len(le.classes_)

    with open(os.path.join(MODEL_SAVE_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    # Add thermodynamic domain features in-place
    print("Adding thermodynamic domain features...", flush=True)
    add_thermodynamic_features(df, inplace=True)

    # Shift target column within each run_id (preventing cross-run contamination)
    TARGET_COL = "future_fault"
    df[TARGET_COL] = df.groupby("run_id", sort=False)["fault_encoded"].shift(-FUTURE_STEP)
    df.dropna(subset=[TARGET_COL], inplace=True)
    df[TARGET_COL] = df[TARGET_COL].astype(np.int64)

    feature_cols = [
        col for col in df.columns
        if col not in METADATA_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]
    print(f"Features used for sequence modeling ({len(feature_cols)} channels): {feature_cols}", flush=True)

    with open(os.path.join(MODEL_SAVE_DIR, "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    # =========================
    # STRATIFIED RUN-BASED SPLIT
    # =========================
    print("Splitting runs (stratified 80/20)...", flush=True)
    run_labels = df.groupby("run_id", sort=False)[TARGET_COL].first().reset_index()
    train_runs, val_runs = train_test_split(
        run_labels,
        test_size=0.2,
        random_state=42,
        stratify=run_labels[TARGET_COL],
    )

    train_mask = df["run_id"].isin(set(train_runs["run_id"]))
    train_df = df.loc[train_mask].copy()
    val_df = df.loc[~train_mask].copy()
    del df  # Free raw dataframe memory before window allocation

    # =========================
    # NORMALIZATION
    # =========================
    print("Standardizing sensor features...", flush=True)
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols]).astype(np.float32)
    val_df[feature_cols] = scaler.transform(val_df[feature_cols]).astype(np.float32)

    with open(os.path.join(MODEL_SAVE_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # =========================
    # SLIDING WINDOW CREATION
    # =========================
    print("Extracting raw 3D time-series windows within runs...", flush=True)
    X_train, y_train = build_run_windows(train_df, feature_cols, TARGET_COL)
    X_val, y_val = build_run_windows(val_df, feature_cols, TARGET_COL)
    del train_df, val_df

    print(f"--> X_train shape: {X_train.shape} | X_val shape: {X_val.shape}", flush=True)

    pin_mem = DEVICE == "cuda"
    train_loader = DataLoader(FaultDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader = DataLoader(FaultDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_mem)

    # =========================
    # PATCHTST MODEL INITIALIZATION
    # =========================
    if USE_HF_PRETRAINED:
        print(f"Loading pre-trained PatchTST backbone from Hugging Face Hub: {HF_PRETRAINED_MODEL_ID}...", flush=True)
        model = PatchTSTForClassification.from_pretrained(
            HF_PRETRAINED_MODEL_ID,
            num_input_channels=len(feature_cols),
            num_targets=num_classes,
            context_length=WINDOW_SIZE,
            scaling=None,
            ignore_mismatched_sizes=True,
        ).to(DEVICE)
    else:
        print("Configuring Scratch PatchTST Transformer model...", flush=True)
        config = PatchTSTConfig(
            num_input_channels=len(feature_cols),
            context_length=WINDOW_SIZE,
            patch_length=16,
            stride=8,
            num_targets=num_classes,
            d_model=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            ffn_dim=256,
            dropout=0.1,
            head_dropout=0.1,
            scaling=None,
            channel_attention=True,
            pooling_type="mean",
        )
        model = PatchTSTForClassification(config).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PatchTST Model Instantiated. Trainable Parameters: {total_params:,}", flush=True)

    # =========================
    # OPTIMIZER, SCHEDULER & LOSS
    # =========================
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=len(train_loader) * EPOCHS,
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=100.0,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # =========================
    # TRAINING LOOP
    # =========================
    def run_epoch(loader, training=True, epoch_num=1, collect_preds=False):
        if training:
            model.train()
            if USE_HF_PRETRAINED:
                for mod in model.modules():
                    if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                        mod.eval()
        else:
            model.eval()

        total_loss = 0.0
        correct = 0
        total_samples = 0
        all_preds, all_labels = [], []
        num_batches = len(loader)
        use_amp = DEVICE == "cuda"

        ctx = torch.enable_grad() if training else torch.inference_mode()
        with ctx:
            for batch_idx, (past_values, labels) in enumerate(loader):
                past_values = past_values.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(past_values=past_values).prediction_logits
                    loss = criterion(logits, labels)

                if training:
                    optimizer.zero_grad(set_to_none=True)
                    grad_scaler.scale(loss).backward()
                    grad_scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                    scheduler.step()

                bs = labels.size(0)
                total_loss += loss.item() * bs
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total_samples += bs

                if collect_preds:
                    all_preds.append(preds.cpu().numpy())
                    all_labels.append(labels.cpu().numpy())

                if training and (batch_idx + 1) % 50 == 0:
                    print(
                        f"  [Epoch {epoch_num} | Batch {batch_idx + 1:03d}/{num_batches}] "
                        f"Step Loss: {loss.item():.4f} | Running Acc: {correct / total_samples * 100:.2f}%",
                        flush=True,
                    )

        avg_loss = total_loss / total_samples
        acc = correct / total_samples
        if collect_preds:
            return avg_loss, acc, np.concatenate(all_labels), np.concatenate(all_preds)
        return avg_loss, acc, None, None

    print("\n--- Starting High-Accuracy PatchTST Model Training ---", flush=True)
    best_val_acc = 0.0
    temp_ckpt = os.path.join(MODEL_SAVE_DIR, "_best_ckpt_tmp.pt")

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        train_loss, train_acc, _, _ = run_epoch(train_loader, training=True, epoch_num=epoch)
        val_loss, val_acc, _, _ = run_epoch(val_loader, training=False, epoch_num=epoch)
        ep_time = time.time() - ep_start

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] ({ep_time:.1f}s) | "
            f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc * 100:.2f}%",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), temp_ckpt)
            print(f"  --> [SAVED] Best weights updated (val_acc = {best_val_acc * 100:.2f}%)", flush=True)

    # =========================
    # FINAL EVALUATION & SAVE
    # =========================
    print("\n--- Final Evaluation on Best Model Weights ---", flush=True)
    model.load_state_dict(torch.load(temp_ckpt, weights_only=True))
    val_loss, val_acc, val_true, val_pred = run_epoch(val_loader, training=False, collect_preds=True)

    print(f"\nFinal Validation Loss: {val_loss:.4f} | Final Validation Accuracy: {val_acc * 100:.2f}%", flush=True)
    print("\nClassification Report:", flush=True)
    print(classification_report(val_true, val_pred, target_names=le.classes_.tolist(), zero_division=0), flush=True)

    model.save_pretrained(MODEL_SAVE_DIR)
    model.config.save_pretrained(MODEL_SAVE_DIR)
    if os.path.exists(temp_ckpt):
        os.remove(temp_ckpt)

    metrics_path = os.path.join(MODEL_SAVE_DIR, "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "val_accuracy": round(float(val_acc), 4),
                "val_loss": round(float(val_loss), 4),
                "trainable_params": int(total_params),
                "num_classes": int(num_classes),
                "num_channels": len(feature_cols),
                "window_size": WINDOW_SIZE,
                "future_step": FUTURE_STEP,
            },
            f,
            indent=2,
        )

    print(f"\nModel and artifacts successfully saved to: {MODEL_SAVE_DIR}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
