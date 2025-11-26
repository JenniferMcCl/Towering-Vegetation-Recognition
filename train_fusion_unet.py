"""
train_fusion_unet.py

Multimodal segmentation (RGB metrics + PC metrics + Vector metrics) using a U-Net.
Assumes tiles are named with a tile_id somewhere in the filename (e.g. tile_123_RGB.tif, tile_123_pc.tif, tile_123_vector.tif, tile_123_label.tif).
"""

import os
import time
import glob
import re
from typing import List, Tuple, Dict, Optional
import random
import math
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
import json

import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
from torchvision.models import resnet34
from torchvision import transforms

import matplotlib.pyplot as plt
from collections import Counter
import shutil

# ---------------------------
# CONFIG - set these paths
# ---------------------------
BASE_FOLDER = "/data/mcclelland/processed/dl_metrics/"
RGB_FOLDER = f"{BASE_FOLDER}rgb_all_interp/"
PC_FOLDER = f"{BASE_FOLDER}pc_all/"
VECTOR_FOLDER = f"{BASE_FOLDER}vector/"

TRAINING_PATH = "/data/mcclelland/processed/training/"

LABEL_FOLDER = f"{TRAINING_PATH}raster/"
OUTPUT_DIR = f"/data/mcclelland/processed/models2/"
NO_DATA_VALUE = -32768


# training settings
SEED = 42
TRAIN_TEST_SPLIT = 0.8   # fraction of tiles used for training
BATCH_SIZE = 8
NUM_WORKERS = 24
NUM_EPOCHS = 60
LR = 1e-4
WEIGHT_DECAY = 1e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 6  # 1..6 vegetation classes + 7 -> Others/other/ignore
IGNORE_LABEL = 255  # if your labels use 255 for ignore, it's handled below

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------
# utilities: find matching tiles
# ---------------------------
TILE_ID_REGEX = re.compile(r"(\d{3}_\d{4})")

def extract_tile_id(path: str) -> Optional[str]:
    """
    Extract tile id from filename using a regex (numbers). If your tile_id is alphanumeric,
    change TILE_ID_REGEX to an appropriate pattern.
    """
    name = os.path.basename(path)
    m = TILE_ID_REGEX.search(name)
    return None if m is None else m.group(1)


def list_tiles_in_folder(folder: str) -> Dict[str, str]:
    """
    Returns dict tile_id -> filepath for all geotiff files in folder.
    If multiple files share same id, last one wins; warning is printed.
    """
    files = glob.glob(os.path.join(folder, "*.tif")) + glob.glob(os.path.join(folder, "*.tiff"))
    d = {}
    duplicates = defaultdict(list)
    for f in files:
        tid = extract_tile_id(f)
        if tid is None:
            continue
        if tid in d:
            duplicates[tid].append(f)
        d[tid] = f
    if duplicates:
        print(f"[WARN] Duplicate tile ids in {folder}: {len(duplicates)} - keep last occurrence.")
    return d


def merge_tile_inputs(tile_tuple, out_dir):
    """
    Merge aligned rasters (RGB, PC, vector metrics) into a single multiband GeoTIFF.
    Only merges the paths that are provided (not None or empty).
    Returns: (tile_id, merged_path, label_path)
    """
    tile_id, rgb_path, pc_path, vec_path, label_path = tile_tuple
    output_name = build_output_name(tile_id, rgb_path, pc_path, vec_path)
    out_path = os.path.join(out_dir, output_name)

    if os.path.exists(out_path):
        return tile_id, out_path, label_path

    # Collect valid sources
    src_paths = []
    for p in [rgb_path, pc_path, vec_path]:
        if p:  # not None or empty string
            src_paths.append(p)

    if not src_paths:
        raise ValueError(f"No valid input rasters provided for tile {tile_id}")

    # Open sources
    src_files = [rasterio.open(p) for p in src_paths]

    # Build metadata based on first valid source
    meta = src_files[0].meta.copy()
    total_bands = sum(src.count for src in src_files)
    meta.update({
        "count": total_bands,
        "dtype": np.float32
    })

    # Write merged raster
    with rasterio.open(out_path, "w", **meta) as dst:
        band_offset = 0
        for src in src_files:
            for b in range(1, src.count + 1):
                dst.write(src.read(b), band_offset + b)
            band_offset += src.count

    # Close sources
    for src in src_files:
        src.close()

    return tile_id, out_path, label_path


def match_tile_paths(rgb_folder="", pc_folder="", vec_folder="", label_folder=""):
    """
    Return list of (tile_id, rgb_path, pc_path, vec_path, label_path) for tile ids present in all non-empty folders.
    If a folder string is empty, that modality is ignored.
    """
    tile_dicts = {}
    modalities = []

    if rgb_folder:
        rgb = list_tiles_in_folder(rgb_folder)
        tile_dicts['rgb'] = rgb
        modalities.append('rgb')
    if pc_folder:
        pc = list_tiles_in_folder(pc_folder)
        tile_dicts['pc'] = pc
        modalities.append('pc')
    if vec_folder:
        vec = list_tiles_in_folder(vec_folder)
        tile_dicts['vec'] = vec
        modalities.append('vec')
    if label_folder:
        lab = list_tiles_in_folder(label_folder)
        tile_dicts['lab'] = lab
        modalities.append('lab')

    # compute intersection of tile_ids
    if not modalities:
        return []

    common = set(tile_dicts[modalities[0]].keys())
    for mod in modalities[1:]:
        common &= set(tile_dicts[mod].keys())

    tiles = []
    for tid in sorted(common):
        tile_entry = [tid]
        for mod in modalities:
            tile_entry.append(tile_dicts[mod][tid])
        tiles.append(tuple(tile_entry))

    print(f"[INFO] Found {len(tiles)} matching tiles across folders: {modalities}")
    return tiles


def build_output_name(tile_id, rgb_path, pc_path, vec_path):
    parts = []

    if rgb_path:
        parts.append("rgb")
    if pc_path:
        parts.append("pc")
    if vec_path:
        parts.append("vec")

    # If no inputs are present, fall back to tile_id only
    if not parts:
        return f"{tile_id}_merged.tif"

    name = tile_id + "_" + "_".join(parts) + "_merged.tif"
    print("Output name:" + name + " used for merge.")
    return name

# ---------------------------
# Dataset
# ---------------------------
def read_geotiff_bands(path: str) -> Tuple[np.ndarray, dict]:
    """
    Read all bands of a geotiff into a numpy array (C, H, W) as float32.
    Returns (arr, meta)
    """
    with rasterio.open(path) as src:
        arr = src.read(out_dtype='float32')  # shape (bands, H, W)
        meta = src.meta.copy()
    return arr.astype(np.float32), meta


class TileSegDataset(Dataset):
    def __init__(self, tiles_or_patches, transforms=None, normalize=True, from_patches=False):
        self.transforms = transforms
        self.normalize = normalize
        self.from_patches = from_patches

        if from_patches:
            # tiles_or_patches is a list of (input_patch_path, label_patch_path)
            self.samples = tiles_or_patches
        else:
            # tiles_or_patches is list of full tile tuples
            # original behavior: crop on-the-fly in __getitem__
            self.tiles = tiles_or_patches

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.from_patches:
            input_path, label_path = self.samples[idx]

            input_img = label_img = None
            with rasterio.open(input_path) as src:
                input_img = src.read(out_dtype='float32')

            with rasterio.open(label_path) as src:
                label_img = src.read(out_dtype='int32')

            return input_img, label_img
        else:
            # original tile cropping logic
            ...


# ---------------------------
# augmentations (basic)
# ---------------------------
def default_augmentations(img: torch.Tensor, lbl: torch.Tensor):
    """
    img: (C,H,W) tensor
    lbl: (H,W) tensor
    returns augmented pair. Basic: random flip, random rotate 90, random crop if large.
    """
    # convert to PIL for convenience
    C, H, W = img.shape
    # To PIL expects C,H,W -> H,W,C
    pil_img = TF.to_pil_image(
        ((img - img.min()) / (img.max() - img.min() + 1e-8)).permute(1, 2, 0).numpy().astype(np.float32))
    pil_lbl = Image.fromarray(lbl.numpy().astype(np.int16))

    # random horizontal flip
    if random.random() > 0.5:
        pil_img = TF.hflip(pil_img)
        pil_lbl = TF.hflip(pil_lbl)
    # random vertical flip
    if random.random() > 0.5:
        pil_img = TF.vflip(pil_img)
        pil_lbl = TF.vflip(pil_lbl)
    # random 90-degree rotation
    k = random.choice([0, 1, 2, 3])
    if k > 0:
        pil_img = pil_img.rotate(90 * k, expand=False)
        pil_lbl = pil_lbl.rotate(90 * k, expand=False)

    img_t = TF.to_tensor(pil_img)  # 3 x H x W but our C may differ -> adapt
    img_t = img_t.permute(0, 1, 2)  # still H,W,C? note: TF.to_tensor returns C,H,W
    # if channels mismatch, pad or truncate channels
    img_np = img_t.numpy()
    # convert back to original channels arrangement: TF.to_tensor returns floats 0..1 normalized
    # we will not try to preserve exact numeric scaling; augmentations are geometric primarily
    img_out = torch.from_numpy(np.transpose(img_np, (0, 1, 2))).float()
    lbl_out = torch.from_numpy(np.array(pil_lbl)).long()
    # If channel mismatch occurs (e.g., TF.to_tensor gives 3 channels while our input has more), we pad/truncate:
    C_target = img.shape[0]
    if img_out.shape[0] < C_target:
        pad = torch.zeros((C_target - img_out.shape[0], img_out.shape[1], img_out.shape[2]), dtype=img_out.dtype)
        img_out = torch.cat([img_out, pad], dim=0)
    elif img_out.shape[0] > C_target:
        img_out = img_out[:C_target]
    return img_out, lbl_out


# ---------------------------
# UNet model (clean, standard)
# ---------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        #check_stats(x, NO_DATA_VALUE)
        return self.conv(x)

# -----------------------
# UNet with optional ResNet34 encoder
# -----------------------
class UNet(nn.Module):
    def __init__(self, in_channels: int, n_classes: int,
                 base_filters: int = 32, dropout: float = 0.2,
                 encoder_type: str = "custom"):
        super().__init__()
        self.encoder_type = encoder_type
        self.dropout = nn.Dropout2d(dropout)

        # -------------------------------------------------------
        # 1. Encoder setup
        # -------------------------------------------------------
        if encoder_type == "resnet34":
            # Channel dimensions from encoder
            enc_channels = [64, 64, 128, 256]  # e1–e4
            center_channels = 512

            backbone = resnet34(weights="IMAGENET1K_V1")
            # Replace first conv to handle arbitrary input channels
            backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

            self.enc1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
            self.pool1 = backbone.maxpool
            self.enc2 = backbone.layer1  # Output: 64 channels
            self.enc3 = backbone.layer2  # Output: 128 channels
            self.enc4 = backbone.layer3  # Output: 256 channels
            self.center = backbone.layer4  # Output: 512 channels

            self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
            self.dec4 = ConvBlock(512, 256)  # up4(512→256) + e4(256) = 512 in

            self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
            self.dec3 = ConvBlock(256, 128)  # up3(256→128) + e3(128) = 256 in

            self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.dec2 = ConvBlock(128, 64)  # up2(128→64) + e2(64) = 128 in

            self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
            self.dec1 = ConvBlock(128, 64)  # up1(64→64) + e1(64) = 128 in

            # --- Final output ---
            self.out_conv = nn.Conv2d(enc_channels[0], n_classes, kernel_size=1)

        else:
            # Custom encoder path
            self.enc1 = ConvBlock(in_channels, base_filters)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = ConvBlock(base_filters, base_filters * 2)
            self.pool2 = nn.MaxPool2d(2)
            self.enc3 = ConvBlock(base_filters * 2, base_filters * 4)
            self.pool3 = nn.MaxPool2d(2)
            self.enc4 = ConvBlock(base_filters * 4, base_filters * 8)
            self.pool4 = nn.MaxPool2d(2)
            self.center = ConvBlock(base_filters * 8, base_filters * 16)

            enc_channels = [base_filters, base_filters * 2,
                            base_filters * 4, base_filters * 8]
            center_channels = base_filters * 16

            self.up4 = nn.ConvTranspose2d(center_channels, enc_channels[3], 2, 2)
            self.dec4 = ConvBlock(center_channels, enc_channels[3])

            self.up3 = nn.ConvTranspose2d(enc_channels[3], enc_channels[2], 2, 2)
            self.dec3 = ConvBlock(enc_channels[3], enc_channels[2])

            self.up2 = nn.ConvTranspose2d(enc_channels[2], enc_channels[1], 2, 2)
            self.dec2 = ConvBlock(enc_channels[2], enc_channels[1])

            self.up1 = nn.ConvTranspose2d(enc_channels[1], enc_channels[0], 2, 2)
            self.dec1 = ConvBlock(enc_channels[1], enc_channels[0])

            # Final output
            self.out_conv = nn.Conv2d(enc_channels[0], n_classes, kernel_size=1)

    # -------------------------------------------------------
    # 3. Forward pass
    # -------------------------------------------------------
    def forward(self, x):
        if self.encoder_type == "custom":
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            e3 = self.enc3(self.pool2(e2))
            e4 = self.enc4(self.pool3(e3))
            c = self.center(self.pool4(e4))
            # Decoder
            d4 = self.dec4(torch.cat([self.up4(c), e4], dim=1))  # 512→256
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))  # 256→128
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # 128→64
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # 64→64

            out = self.out_conv(d1)

        elif self.encoder_type == "resnet34":
            # ResNet forward structure
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            e3 = self.enc3(e2)
            e4 = self.enc4(e3)
            c = self.center(e4)

            d4 = self.dec4(torch.cat([self.up4(c), e4], dim=1))  # 512→256
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))  # 256→128
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # 128→64
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # 64→64

            out = self.out_conv(d1)

        return out

# ---------------------------
# Loss and metrics
# ---------------------------
def masked_cross_entropy_loss(pred, target, ignore_index=-1):
    """
    pred: (B, C, H, W)
    target: (B, H, W) with values -1..NUM_CLASSES-1
    """
    # Replace no-data values
    target = target.clone()
    target[target == NO_DATA_VALUE] = ignore_index

    # Debug logits
    if torch.isnan(pred).any() or torch.isinf(pred).any():
        print("LOGIT ERROR:",
              pred.min().item(), pred.max().item(),
              torch.isnan(pred).sum(), torch.isinf(pred).sum())

    # Optional: stabilize logits
    pred = torch.clamp(pred, -50, 50)

    loss = F.cross_entropy(pred, target.long(), ignore_index=ignore_index)
    return loss


def compute_confusion_matrix(preds, targets, num_classes, ignore_index=-1):
    """
    preds: (N,H,W) predicted class ints
    targets: (N,H,W) int, -1 for ignore
    returns confusion matrix (num_classes x num_classes) where rows = true, cols = pred
    """
    mask = (targets != ignore_index)
    valid_true = targets[mask]
    valid_pred = preds[mask]
    if valid_true.numel() == 0:
        return torch.zeros((num_classes, num_classes), dtype=torch.long)
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for t, p in zip(valid_true.view(-1), valid_pred.view(-1)):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t.long(), p.long()] += 1
    return cm


def per_class_iou_f1(cm: torch.Tensor):
    """
    cm: confusion matrix (num_classes x num_classes)
    returns dict with per-class iou and f1, plus mean_iou mean_f1
    """
    eps = 1e-7
    TP = cm.diag().float()
    FP = cm.sum(dim=0).float() - TP
    FN = cm.sum(dim=1).float() - TP
    IoU = TP / (TP + FP + FN + eps)
    Precision = TP / (TP + FP + eps)
    Recall = TP / (TP + FN + eps)
    F1 = 2 * Precision * Recall / (Precision + Recall + eps)
    mean_iou = IoU.mean().item()
    mean_f1 = F1.mean().item()
    stats = {
        'per_class_iou': IoU.tolist(),
        'per_class_f1': F1.tolist(),
        'mean_iou': mean_iou,
        'mean_f1': mean_f1
    }
    return stats


# ---------------------------
# Trainer class
# ---------------------------
@dataclass
class TrainerConfig:
    batch_size: int = BATCH_SIZE
    num_epochs: int = NUM_EPOCHS
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    num_workers: int = NUM_WORKERS
    device: torch.device = DEVICE
    model_save_path: str = os.path.join(OUTPUT_DIR, "best_model.pth")
    scheduler_patience: int = 6
    scheduler_factor: float = 0.5


class Trainer:
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, cfg: TrainerConfig):
        self.model = model.to(cfg.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.optim = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optim, patience=cfg.scheduler_patience, factor=cfg.scheduler_factor
        )
        self.best_val_iou = -1.0
        self.start_epoch = 1
        self.total_time = 0

        # metric tracking
        self.train_losses, self.val_losses, self.val_ious, self.epochs = [], [], [], []

        # try to resume if checkpoint exists
        if os.path.exists(cfg.model_save_path):
            self._load_checkpoint(cfg.model_save_path)

    # ---------------------------
    # TRAINING AND EVALUATION
    # ---------------------------
    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        for imgs, lbls in self.train_loader:
            imgs, lbls = imgs.to(self.cfg.device), lbls.to(self.cfg.device)
            self.optim.zero_grad()
            logits = self.model(imgs)

            if lbls.ndim == 4 and lbls.size(1) == 1:
                lbls = lbls.squeeze(1)

            # Convert to int immediately
            lbls = lbls.long()

            # Shift labels
            lbls = lbls - 1

            # Replace no-data
            lbls[lbls == -32769] = NO_DATA_VALUE

            # Final safety check
            assert lbls.dtype == torch.long

            if lbls.shape[1:] != logits.shape[2:]:
                # crop labels to match logits
                lbls = lbls[:, :logits.shape[2], :logits.shape[3]]

            loss = masked_cross_entropy_loss(logits, lbls, ignore_index=IGNORE_LABEL)
            loss.backward()
            self.optim.step()
            running_loss += loss.item() * imgs.size(0)
        return running_loss / len(self.train_loader.dataset)

    def eval_epoch(self):
        self.model.eval()
        cm_total = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
        running_loss = 0.0
        with torch.no_grad():
            for imgs, lbls in self.val_loader:
                imgs, lbls = imgs.to(self.cfg.device), lbls.to(self.cfg.device)
                logits = self.model(imgs)

                if lbls.ndim == 4 and lbls.size(1) == 1:
                    lbls = lbls.squeeze(1)

                # Convert to int immediately
                lbls = lbls.long()

                # Shift labels
                lbls = lbls - 1

                # Replace no-data
                lbls[lbls == -32769] = NO_DATA_VALUE

                # Final safety check
                assert lbls.dtype == torch.long
                if lbls.shape[1:] != logits.shape[2:]:
                    # crop labels to match logits
                    lbls = lbls[:, :logits.shape[2], :logits.shape[3]]

                loss = masked_cross_entropy_loss(logits, lbls, ignore_index=IGNORE_LABEL)
                running_loss += loss.item() * imgs.size(0)
                preds = logits.argmax(dim=1).cpu()
                cm = compute_confusion_matrix(preds, lbls.cpu(), NUM_CLASSES, ignore_index=IGNORE_LABEL)
                cm_total += cm

        stats = per_class_iou_f1(cm_total)
        val_loss = running_loss / len(self.val_loader.dataset)
        return val_loss, stats, cm_total

    # ---------------------------
    # MAIN TRAINING LOOP
    # ---------------------------
    def fit(self, num_epochs: int):
        for epoch in range(self.start_epoch, num_epochs + 1):
            start = time.time()

            train_loss = self.train_epoch()
            val_loss, val_stats, cm = self.eval_epoch()
            mean_iou = val_stats["mean_iou"]

            self.sched.step(val_loss)

            # track metrics
            self.epochs.append(epoch)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_ious.append(mean_iou)

            print(f"[E{epoch:03d}] TrainLoss: {train_loss:.4f} ValLoss: {val_loss:.4f} mIoU: {mean_iou:.4f} mF1: {val_stats['mean_f1']:.4f}")

            # save checkpoint if best IoU improved
            if mean_iou > self.best_val_iou:
                self.best_val_iou = mean_iou
                self._save_checkpoint(epoch, train_loss, val_loss)
                print(f"[INFO] Saved best model to {self.cfg.model_save_path} (mIoU={mean_iou:.4f})")

            self.total_time += (time.time() - start) / 60

        print(f"[INFO] Total training time: {self.total_time:.2f} minutes")

        # save metrics at the end
        metrics = {
            "epochs": self.epochs,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_ious": self.val_ious,
        }
        with open(os.path.join(OUTPUT_DIR, "metrics_pc_vec_6.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        # final evaluation
        val_loss, val_stats, _ = self.eval_epoch()
        print("[FINAL EVAL]", val_stats)
        return val_stats

    # ---------------------------
    # CHECKPOINT MANAGEMENT
    # ---------------------------
    def _save_checkpoint(self, epoch, train_loss, val_loss):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optim.state_dict(),
            "scheduler_state_dict": self.sched.state_dict() if self.sched else None,
            "best_val_iou": self.best_val_iou,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, self.cfg.model_save_path)

    def _load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.cfg.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optim.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint["scheduler_state_dict"]:
            self.sched.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_iou = checkpoint.get("best_val_iou", -1.0)
        print(f"[INFO] Resuming from checkpoint (epoch {checkpoint['epoch']}, mIoU={self.best_val_iou:.4f})")

# ---------------------------
# helper: build dataloaders and run
# ---------------------------

def check_stats(x, custom_nan):
    # Detach so numpy can read it
    x_np = x.detach().cpu().numpy()

    # Replace custom nan
    x_clean = np.where(x_np == custom_nan, np.nan, x_np)

    mn = np.nanmin(x_clean)
    mx = np.nanmax(x_clean)
    mu = np.nanmean(x_clean)
    sd = np.nanstd(x_clean)

    # Conditions
    check_vals = {1e6, 1e9, np.inf, -np.inf}
    if (mn in check_vals or mx in check_vals or
        mu in check_vals or sd in check_vals or
        not (0 <= mn <= 1) or not (0 <= mx <= 1)):

        for c in range(x.shape[1]):
            xc = x_np[:, c]
            print(
                f"Channel {c}: min={np.min(xc)}, max={np.max(xc)}, "
                f"mean={np.mean(xc)}, std={np.std(xc)}"
            )

def balance_patches(pairs, nodata=-1, output_plot="class_distribution.png", balance_factor=1.0):
    """
    Removes fully-nodata label patches, computes class distribution,
    plots class histogram, and duplicates underrepresented classes.

    Parameters
    ----------
    pairs : list of tuple
        (image_path, label_path)
    nodata : int or float
        Custom nodata value used in label TIFFs.
    output_plot : str
        Path for saving class distribution PNG.
    balance_factor : float
        Scaling factor for duplication intensity (1.0 = perfect balance).
    """

    valid_pairs = []
    class_counts = Counter()

    print(f"[INFO] Amount initial patches: {len(pairs)}")

    # Step 1: Filter out nodata-only patches and count class frequencies
    for img_path, label_path in pairs:
        with rasterio.open(label_path) as src:
            label = src.read(1)

        # Mask nodata values
        mask = (label != nodata) & ~np.isnan(label)
        if not np.any(mask):
            continue  # skip fully-nodata patches

        valid_pairs.append((img_path, label_path))
        unique, counts = np.unique(label[mask], return_counts=True)
        for u, c in zip(unique, counts):
            class_counts[int(u)] += c

    # Step 2: Compute total & relative frequencies
    total_pixels = sum(class_counts.values())
    class_freqs = {cls: cnt / total_pixels for cls, cnt in class_counts.items()}

    # Step 3: Plot class distribution
    plt.figure(figsize=(8, 4))
    plt.bar(class_freqs.keys(), class_freqs.values(), color='skyblue')
    plt.xlabel("Class ID")
    plt.ylabel("Proportion of pixels")
    plt.title(f"Class Distribution over {len(valid_pairs)} non-nodata patches")
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(output_plot, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved distribution plot to {output_plot}")
    print(f"[INFO] Amount valid patches: {len(valid_pairs)}")

    # Step 4: Balance dataset by duplicating underrepresented classes
    target_count = max(class_counts.values())
    duplicated_pairs = []

    for img_path, label_path in valid_pairs:
        with rasterio.open(label_path) as src:
            label = src.read(1)

        # Count class composition in this patch
        mask = (label != nodata) & ~np.isnan(label)
        unique, counts = np.unique(label[mask], return_counts=True)
        dominant_class = unique[np.argmax(counts)]

        # Duplicate patches dominated by underrepresented classes
        if class_counts[dominant_class] < target_count * balance_factor:
            img_copy = img_path.replace(".tif", "_2.tif")
            lbl_copy = label_path.replace(".tif", "_2_label.tif")
            shutil.copy(img_path, img_copy)
            shutil.copy(label_path, lbl_copy)
            duplicated_pairs.append((img_copy, lbl_copy))

    all_pairs = valid_pairs + duplicated_pairs

    print(f"[INFO] Duplicated {len(duplicated_pairs)} patches for balancing.")
    print(f"[INFO] Total dataset now: {len(all_pairs)} patches.")

    return all_pairs, class_counts, class_freqs

def crop_tile_to_patches(tile_tuple, target_size=(512, 512), out_dir=None, overlap=0.25):
    """
    Crop a merged tile and its corresponding label into patches with optional overlap.

    Args:
        tile_tuple: (tile_id, input_tile_path, label_path)
        target_size: (height, width) of patch
        overlap: fraction of overlap between patches (0–1)
        out_dir: if set, write patches to disk; else return in memory
    Returns:
        List of patch paths or dicts with 'data' and 'label'
    """
    tile_id, tile_path, label_path = tile_tuple

    patch_h, patch_w = target_size
    patches = []

    step_y = int(patch_h * (1 - overlap))
    step_x = int(patch_w * (1 - overlap))

    with rasterio.open(tile_path) as src_input, rasterio.open(label_path) as src_label:
        height, width = src_input.height, src_input.width
        profile_input = src_input.profile.copy()
        profile_label = src_label.profile.copy()

        for y in range(0, height - patch_h + 1, step_y):
            for x in range(0, width - patch_w + 1, step_x):
                window = Window(x, y, patch_w, patch_h)
                transform = src_input.window_transform(window)

                input_patch = src_input.read(window=window)
                label_patch = src_label.read(1, window=window)  # assume single-band labels

                # Truncate decimal parts (e.g., 1.1 → 1)
                label_patch = np.trunc(label_patch).astype(np.int32)

                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    base = os.path.splitext(os.path.basename(tile_path))[0]
                    input_name = f"{base}_x{x}_y{y}_h{patch_h}_w{patch_w}.tif"
                    label_name = f"{base}_x{x}_y{y}_h{patch_h}_w{patch_w}_label.tif"

                    input_path = os.path.join(out_dir, input_name)
                    label_path_out = os.path.join(out_dir, label_name)

                    if not (os.path.exists(input_path) and os.path.exists(label_path_out)):

                        profile_input.update({
                            "height": patch_h,
                            "width": patch_w,
                            "transform": transform
                        })
                        profile_label.update({
                            "height": patch_h,
                            "width": patch_w,
                            "transform": transform,
                            "dtype": rasterio.int32
                        })

                        with rasterio.open(input_path, "w", **profile_input) as dst:
                            dst.write(input_patch)
                        with rasterio.open(label_path_out, "w", **profile_label) as dst:
                            dst.write(label_patch, 1)

                    patches.append((input_path, label_path_out))
                else:
                    print("[INFO] Directory for patches not given.")
                    return tile_id, patches

    print(
        f"[INFO] Cropped {tile_path} into {len(patches)} patches ({patch_h}×{patch_w}, overlap={overlap*100:.0f}%)"
    )
    return tile_id, patches

def prepare_train_val_datasets(
    tiles,
    train_test_split=0.8,
    detect_scene_from_filename=False,
    target_size=(512, 512),
    default_augmentations=None,
    crop_function=None,
):
    """
    Splits tiles into train/validation datasets after cropping them
    into smaller patches of `target_size`.

    Parameters
    ----------
    tiles : list[str or Path]
        Paths to large tile rasters.
    train_test_split : float, optional
        Fraction of patches to use for training.
    detect_scene_from_filename : bool, optional
        If True, group tiles by detected scene IDs (e.g., '540_5929') before splitting.
    target_size : tuple[int, int], optional
        Height and width of the target patches.
    default_augmentations : callable, optional
        Data augmentations for training set.
    crop_function : callable
        Function that takes a tile path and `target_size`, and returns a list of patch objects
        (or their file paths). Required.

    Returns
    -------
    train_ds : TileSegDataset
    val_ds : TileSegDataset
    """
    if crop_function is None:
        raise ValueError("You must provide a crop_function(tile_path, target_size) that returns patches.")

    out_dir = f"{OUTPUT_DIR}tmp/"

    # --- 1️⃣ Crop each large tile into patches ---
    all_patches = []
    all_ids = ""
    for tile in tiles:
        tile = merge_tile_inputs(tile, out_dir)
        tile_id, out_path, label_path = tile
        #with rasterio.open(out_path) as src_input, rasterio.open(label_path) as src_label:
        #    metrics = src_input.read(1)
        #    labels = src_label.read(1)
        #    print("Reading content")

        tile_id, patches = crop_function(tile, target_size, out_dir)
        all_patches.extend(patches)
        all_ids += "_" + tile_id
    print(f"[INFO] Created {len(all_patches)} total patches from {len(tiles)} tiles.")

    all_patches_new = balance_patches(all_patches, NO_DATA_VALUE, out_dir + "distribution" + all_ids + ".png")
    all_patches, _, _ = all_patches_new

    # --- 2️⃣ Optional scene-based grouping ---
    if detect_scene_from_filename:
        pattern = re.compile(r"\d+_\d+")
        tile_groups = defaultdict(list)
        for patch in all_patches:
            name = getattr(patch, "name", None) or str(patch)
            match = pattern.search(name)
            scene_id = match.group(0) if match else "unknown"
            tile_groups[scene_id].append(patch)

        scene_ids = list(tile_groups.keys())
        random.shuffle(scene_ids)
        n_train = int(len(scene_ids) * train_test_split)
        train_ids = scene_ids[:n_train]
        val_ids = scene_ids[n_train:]

        train_tiles = [t for sid in train_ids for t in tile_groups[sid]]
        val_tiles = [t for sid in val_ids for t in tile_groups[sid]]

        print(f"[INFO] Split by {len(scene_ids)} scenes.")
    else:
        # --- 3️⃣ Random split across all patches ---
        random.shuffle(all_patches)
        n_train = int(len(all_patches) * train_test_split)
        train_tiles = all_patches[:n_train]
        val_tiles = all_patches[n_train:]

    print(f"[INFO] Train patches: {len(train_tiles)}  Val patches: {len(val_tiles)}")

    # --- 4️⃣ Create datasets ---
    train_ds = TileSegDataset(
        train_tiles,
        transforms=default_augmentations,
        normalize=True,
        from_patches=True  # <-- optional flag in your dataset to indicate pre-cropped
    )

    val_ds = TileSegDataset(
        val_tiles,
        transforms=None,
        normalize=True,
        from_patches=True
    )

    return train_ds, val_ds

def build_and_run(rgb_folder, pc_folder, vec_folder, label_folder,
                  batch_size=BATCH_SIZE, target_size=None):

    run_id = 0
    tile_ids = "540_5929_560_5928_540_5929_541_5928_537_5931_538_5930_splitscenes"

    if run_id > 0:

        ALL_RGB = rgb_folder
        ALL_PC = pc_folder
        ALL_VEC = vec_folder

        # --- Mapping depending on run_id ---
        folder_config = {
            1: {"rgb": "", "pc": ALL_PC, "vec": ALL_VEC,
                "train": "train_patches_pc_vec_metrics.json",
                "val": "val_patches_pc_vec_metrics.json",
                "model": f"best_md_{tile_ids}_pc_vec.pth"},

            2: {"rgb": ALL_RGB, "pc": "", "vec": ALL_VEC,
                "train": "train_patches_rgb_vec_metrics.json",
                "val": "val_patches_rgb_vec_metrics.json",
                "model": f"best_md_{tile_ids}_rgb_vec.pth"},

            3: {"rgb": ALL_RGB, "pc": ALL_PC, "vec": "",
                "train": "train_patches_rgb_pc_metrics.json",
                "val": "val_patches_rgb_pc_metrics.json",
                "model": f"best_md_{tile_ids}_rgb_pc.pth"},
        }

        # --- Load selected config ---
        cfg = folder_config[run_id]

        rgb_folder = cfg["rgb"]
        pc_folder = cfg["pc"]
        vec_folder = cfg["vec"]

        train_path = os.path.join(OUTPUT_DIR, cfg["train"])
        val_path = os.path.join(OUTPUT_DIR, cfg["val"])
        model_name = cfg["model"]

        print(f"[INFO] run_id={run_id}")
        print(f"[INFO] rgb_folder = {rgb_folder or 'EMPTY'}")
        print(f"[INFO] pc_folder  = {pc_folder or 'EMPTY'}")
        print(f"[INFO] vec_folder = {vec_folder or 'EMPTY'}")
        print(f"[INFO] train_path = {train_path}")
        print(f"[INFO] val_path   = {val_path}")
        print(f"[INFO] model_name = {model_name}")

        tiles = match_tile_paths(rgb_folder, pc_folder, vec_folder, label_folder)
        tiles = [t[:run_id] + ("",) + t[run_id:] for t in tiles]
    else:
        tiles = match_tile_paths(rgb_folder, pc_folder, vec_folder, label_folder)
        train_path = os.path.join(OUTPUT_DIR, f"train_patches_{tile_ids}_all_metrics.json")
        val_path = os.path.join(OUTPUT_DIR, f"val_patches_{tile_ids}_all_metrics.json")
        model_name = os.path.join(OUTPUT_DIR, f"best_md_{tile_ids}_all_metrics.pth")

    if len(tiles) == 0:
        raise RuntimeError("No matching tiles found. Check folder contents and tile_id extraction pattern.")

    if os.path.exists(train_path) and os.path.exists(val_path):
        with open(train_path) as f:
            train_patches = json.load(f)

        with open(val_path) as f:
            val_patches = json.load(f)

        train_ds = TileSegDataset(train_patches, from_patches=True)
        val_ds = TileSegDataset(val_patches, from_patches=True)
    else:
        train_ds, val_ds = prepare_train_val_datasets(
            tiles,
            train_test_split=TRAIN_TEST_SPLIT,
            detect_scene_from_filename=True,  # group by "540_5929" IDs
            target_size=(target_size, target_size),
            default_augmentations=default_augmentations,
            crop_function=crop_tile_to_patches
        )

        train_patches = train_ds.samples
        val_patches = val_ds.samples

        if train_path and val_path:
            with open(train_path, "w") as f:
                json.dump(train_patches, f, indent=2)

            with open(val_path, "w") as f:
                json.dump(val_patches, f, indent=2)

    # infer input channels from first sample
    sample_img, sample_lbl = train_ds[0]
    in_channels = sample_img.shape[0]
    print(f"[INFO] Inferred input channels: {in_channels}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, batch_size // 2), shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=True)

    #model = UNet(in_channels=in_channels, n_classes=NUM_CLASSES, base_filters=32, dropout=0.2)

    #state_dict = torch.load("/data/mcclelland/processed/dl_metrics/models/unet/best_model_1.pth", map_location="cpu")
    #state_dict.pop("out_conv.weight", None)
    #state_dict.pop("out_conv.bias", None)
    #model.load_state_dict(state_dict, strict=False)

    # 4. Replace output layer with correct number of classes (6)
    #model.out_conv = nn.Conv2d(model.out_conv.in_channels, 6, kernel_size=1)

    model = UNet(
        in_channels=in_channels,
        n_classes=NUM_CLASSES,
        encoder_type="resnet34"  # ← transfer learning ON
    )

    model_save_path = os.path.join(OUTPUT_DIR, model_name)
    cfg = TrainerConfig(batch_size=batch_size, num_epochs=NUM_EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY,
                        num_workers=NUM_WORKERS, device=DEVICE, model_save_path= model_save_path)

    #cfg = TrainerConfig(batch_size=batch_size, num_epochs=20, lr=1e-3, weight_decay=WEIGHT_DECAY,
    #                    num_workers=NUM_WORKERS, device=DEVICE)

    trainer = Trainer(model, train_loader, val_loader, cfg)
    stats = trainer.fit(cfg.num_epochs)

    return stats

# ---------------------------
# ENTRYPOINT
# ---------------------------
if __name__ == "__main__":
    # optional: set target_size to crop/resize tiles to a common input size (e.g., 512x512)
    TARGET_SIZE = 256  # or (512,512)

    results = build_and_run(RGB_FOLDER, PC_FOLDER, VECTOR_FOLDER, LABEL_FOLDER, batch_size=BATCH_SIZE,
                            target_size=TARGET_SIZE)
    print("Training complete. Final stats:", results)
