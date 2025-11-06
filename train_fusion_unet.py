"""
train_fusion_unet.py

Multimodal segmentation (RGB metrics + PC metrics + Vector metrics) using a U-Net.
Assumes tiles are named with a tile_id somewhere in the filename (e.g. tile_123_RGB.tif, tile_123_pc.tif, tile_123_vector.tif, tile_123_label.tif).
"""

import os
import glob
import re
from typing import List, Tuple, Dict, Optional
import random
import math
import numpy as np
from collections import defaultdict
from dataclasses import dataclass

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

# ---------------------------
# CONFIG - set these paths
# ---------------------------
BASE_FOLDER = "/data/mcclelland/processed/dl_metrics/"
RGB_FOLDER = f"{BASE_FOLDER}rgb_all_interp/"
PC_FOLDER = f"{BASE_FOLDER}pc_all/"
VECTOR_FOLDER = f"{BASE_FOLDER}vector/"

LABEL_FOLDER = "/data/mcclelland/processed/training/raster/"
OUTPUT_DIR = f"{BASE_FOLDER}models/unet/"


# training settings
SEED = 42
TRAIN_TEST_SPLIT = 0.8   # fraction of tiles used for training
BATCH_SIZE = 4
NUM_WORKERS = 4
NUM_EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 8  # 0..6 vegetation classes + 7 -> Others/other/ignore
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
    """
    tile_id, rgb_path, pc_path, vec_path, label_path = tile_tuple
    out_path = os.path.join(out_dir, f"{tile_id}_merged.tif")

    with rasterio.open(rgb_path) as rgb, \
            rasterio.open(pc_path) as pc, \
            rasterio.open(vec_path) as vec:

        meta = rgb.meta.copy()
        meta.update({
            "count": rgb.count + pc.count + vec.count,
            "dtype": np.float32
        })

        with rasterio.open(out_path, "w", **meta) as dst:
            offset = 0
            for src in [rgb, pc, vec]:
                for b in range(1, src.count + 1):
                    dst.write(src.read(b), offset + b)
                offset += src.count

    return (tile_id, out_path, label_path)


def match_tile_paths(rgb_folder, pc_folder, vec_folder, label_folder):
    """
    Return list of (tile_id, rgb_path, pc_path, vec_path, label_path) for tile ids present in all folders.
    """
    rgb = list_tiles_in_folder(rgb_folder)
    pc = list_tiles_in_folder(pc_folder)
    vec = list_tiles_in_folder(vec_folder)
    lab = list_tiles_in_folder(label_folder)

    common = set(rgb.keys()) & set(pc.keys()) & set(vec.keys()) & set(lab.keys())
    tiles = []
    for tid in sorted(common):
        tiles.append((tid, rgb[tid], pc[tid], vec[tid], lab[tid]))
    print(f"[INFO] Found {len(tiles)} matching tiles across folders.")
    return tiles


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
    """
    Loads RGB-metrics, PC-metrics, Vector-metrics and label per tile, returns a fused tensor.
    """

    def __init__(self, tile_list: List[Tuple[str, str, str, str, str]],
                 transforms=None,
                 normalize: bool = True,
                 target_size: Optional[Tuple[int, int]] = None,
                 ignore_label_value: int = IGNORE_LABEL):
        """
        tile_list: list of tuples (tile_id, rgb_path, pc_path, vec_path, label_path)
        transforms: augmentation function that accepts (image_tensor, label_tensor) and returns augmented pair
        normalize: per-band normalization to zero mean/unit std (computed per tile)
        target_size: if specified, resample all rasters to this (H,W) using nearest for labels, bilinear for inputs
        """
        self.tiles = tile_list
        self.transforms = transforms
        self.normalize = normalize
        self.target_size = target_size
        self.ignore_label = ignore_label_value

    def __len__(self):
        return len(self.tiles)

    def _read_label(self, path: str, out_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Return integer label array of shape (H, W).
        Map values outside 0..6 to class 7 (Others). If IGNORE_LABEL exists, set to -1 for loss masking.
        """
        arr, meta = read_geotiff_bands(path)
        # if multi-band label, take first band
        lbl = arr[0].astype(np.int32)
        # if resampling needed
        if out_shape is not None and (lbl.shape[0] != out_shape[0] or lbl.shape[1] != out_shape[1]):
            # use nearest resampling
            with rasterio.open(path) as src:
                lbl = src.read(1, out_shape=out_shape, resampling=Resampling.nearest)
        # convert nodata / ignore label
        mask_ignore = np.zeros_like(lbl, dtype=bool)
        if self.ignore_label in np.unique(lbl):
            mask_ignore = (lbl == self.ignore_label)
        # map everything not in 0..6 to 7 (Others)
        safe = np.where((lbl >= 0) & (lbl <= 6), lbl, 7)
        # encode ignored as -1
        safe[mask_ignore] = -1
        return safe.astype(np.int16)

    def _read_and_stack_inputs(self, rgb_path, pc_path, vec_path, out_shape=None) -> Tuple[np.ndarray, dict]:
        """
        Returns stacked input array (C,H,W) float32 and metadata from RGB file.
        Ensures shapes match by resampling pc and vec to rgb shape if necessary.
        """
        rgb, meta_rgb = read_geotiff_bands(rgb_path)
        pc, meta_pc = read_geotiff_bands(pc_path)
        vec, meta_vec = read_geotiff_bands(vec_path)

        h, w = rgb.shape[1], rgb.shape[2]

        def resample_if_needed(arr, meta, target_shape):
            if arr.shape[1] == target_shape[0] and arr.shape[2] == target_shape[1]:
                return arr
            # perform bilinear resampling for inputs
            bands, _, _ = arr.shape
            out = np.zeros((bands, target_shape[0], target_shape[1]), dtype=np.float32)
            with rasterio.open('/vsimem/tmp.tif', 'w', driver='GTiff',
                               height=meta['height'], width=meta['width'],
                               count=meta['count'], dtype=meta['dtype'], crs=meta.get('crs'),
                               transform=meta.get('transform')) as tmp:
                tmp.write(arr)
                # now read with out_shape
                out = tmp.read(out_shape=target_shape, resampling=Resampling.bilinear)
            return out

        if pc.shape[1] != h or pc.shape[2] != w:
            pc = resample_if_needed(pc, meta_pc, (h, w))
        if vec.shape[1] != h or vec.shape[2] != w:
            vec = resample_if_needed(vec, meta_vec, (h, w))

        # optionally resample to target_size
        if self.target_size is not None:
            th, tw = self.target_size
            if (h, w) != (th, tw):
                rgb = resample_if_needed(rgb, meta_rgb, (th, tw))
                pc = resample_if_needed(pc, meta_pc, (th, tw))
                vec = resample_if_needed(vec, meta_vec, (th, tw))
                h, w = th, tw

        # stack channels: rgb first, then pc, then vec
        stacked = np.vstack([rgb, pc, vec]).astype(np.float32)

        return stacked, meta_rgb

    def __getitem__(self, idx):
        tid, rgb_path, pc_path, vec_path, lab_path = self.tiles[idx]
        # read inputs and labels
        stacked, meta = self._read_and_stack_inputs(rgb_path, pc_path, vec_path,
                                                    out_shape=None if self.target_size is None else (
                                                        self.target_size[0], self.target_size[1]))
        h, w = stacked.shape[1], stacked.shape[2]
        label = self._read_label(lab_path, out_shape=(h, w))

        # normalize per-band if requested
        if self.normalize:
            # simple per-band normalization: (x - mean) / std ; if std==0, keep 0
            bands = stacked.shape[0]
            for b in range(bands):
                band = stacked[b]
                m = np.nanmean(band)
                s = np.nanstd(band)
                if s == 0 or np.isnan(s):
                    stacked[b] = band - m
                else:
                    stacked[b] = (band - m) / s

        # convert to torch tensors
        img = torch.from_numpy(stacked).float()  # C, H, W
        lbl = torch.from_numpy(label).long()  # H, W (values -1..7)

        # transforms (augmentations)
        if self.transforms:
            img, lbl = self.transforms(img, lbl)

        return img, lbl, tid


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
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if not mid_ch:
            mid_ch = out_ch
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, base_filters: int = 32,
                 dropout: float = 0.2, encoder_type: str = "custom"):

        super().__init__()
        self.encoder_type = encoder_type

        if encoder_type == "resnet34":
            backbone = resnet34(weights="IMAGENET1K_V1")
            backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.enc1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
            self.pool1 = backbone.maxpool
            self.enc2 = backbone.layer1
            self.enc3 = backbone.layer2
            self.enc4 = backbone.layer3
            self.center = backbone.layer4
            base_filters = 64  # decoder adapts automatically downstream

        else:  # your original encoder
            self.enc1 = ConvBlock(in_channels, base_filters)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = ConvBlock(base_filters, base_filters * 2)
            self.pool2 = nn.MaxPool2d(2)
            self.enc3 = ConvBlock(base_filters * 2, base_filters * 4)
            self.pool3 = nn.MaxPool2d(2)
            self.enc4 = ConvBlock(base_filters * 4, base_filters * 8)
            self.pool4 = nn.MaxPool2d(2)
            self.center = ConvBlock(base_filters * 8, base_filters * 16)

        # decoder stays unchanged
        self.up4 = nn.ConvTranspose2d(base_filters * 16, base_filters * 8, 2, 2)
        self.dec4 = ConvBlock(base_filters * 16, base_filters * 8)

        self.up3 = nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 2, 2)
        self.dec3 = ConvBlock(base_filters * 8, base_filters * 4)

        self.up2 = nn.ConvTranspose2d(base_filters * 4, base_filters * 2, 2, 2)
        self.dec2 = ConvBlock(base_filters * 4, base_filters * 2)

        self.up1 = nn.ConvTranspose2d(base_filters * 2, base_filters, 2, 2)
        self.dec1 = ConvBlock(base_filters * 2, base_filters)

        self.out_conv = nn.Conv2d(base_filters, n_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        c = self.center(self.pool4(e4)) if self.encoder_type == "custom" else self.center(e4)
        d4 = self.dec4(torch.cat([self.up4(c), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)

# ---------------------------
# Loss and metrics
# ---------------------------
def masked_cross_entropy_loss(pred, target, ignore_index=-1):
    """
    pred: (B, C, H, W)
    target: (B, H, W) with values -1..NUM_CLASSES-1
    """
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
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optim, patience=cfg.scheduler_patience,
                                                                factor=cfg.scheduler_factor, verbose=True)
        self.best_val_iou = -1.0

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        for imgs, lbls, _ in self.train_loader:
            imgs = imgs.to(self.cfg.device)
            lbls = lbls.to(self.cfg.device)
            self.optim.zero_grad()
            logits = self.model(imgs)
            loss = masked_cross_entropy_loss(logits, lbls, ignore_index=-1)
            loss.backward()
            self.optim.step()
            running_loss += loss.item() * imgs.size(0)
        return running_loss / len(self.train_loader.dataset)

    def eval_epoch(self):
        self.model.eval()
        cm_total = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long)
        running_loss = 0.0
        with torch.no_grad():
            for imgs, lbls, _ in self.val_loader:
                imgs = imgs.to(self.cfg.device)
                lbls = lbls.to(self.cfg.device)
                logits = self.model(imgs)
                loss = masked_cross_entropy_loss(logits, lbls, ignore_index=-1)
                running_loss += loss.item() * imgs.size(0)
                preds = logits.argmax(dim=1).cpu()
                cm = compute_confusion_matrix(preds, lbls.cpu(), NUM_CLASSES, ignore_index=-1)
                cm_total += cm
        stats = per_class_iou_f1(cm_total)
        val_loss = running_loss / len(self.val_loader.dataset)
        return val_loss, stats, cm_total

    def fit(self, num_epochs: int):
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch()
            val_loss, val_stats, cm = self.eval_epoch()
            self.sched.step(val_loss)
            mean_iou = val_stats['mean_iou']
            print(
                f"[E{epoch}] TrainLoss: {train_loss:.4f} ValLoss: {val_loss:.4f} mIoU: {mean_iou:.4f} mF1: {val_stats['mean_f1']:.4f}")
            # save best
            if mean_iou > self.best_val_iou:
                self.best_val_iou = mean_iou
                torch.save(self.model.state_dict(), self.cfg.model_save_path)
                print(f"[INFO] Saved best model to {self.cfg.model_save_path} (mIoU={mean_iou:.4f})")
        # final evaluation
        val_loss, val_stats, cm = self.eval_epoch()
        print("[FINAL EVAL]", val_stats)
        return val_stats


# ---------------------------
# helper: build dataloaders and run
# ---------------------------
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

    # --- 1️⃣ Crop each large tile into patches ---
    all_patches = []
    for tile in tiles:
        patches = crop_function(tile, target_size)
        all_patches.extend(patches)
    print(f"[INFO] Created {len(all_patches)} total patches from {len(tiles)} tiles.")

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
    train_ds = TileSegDataset(train_tiles, transforms=default_augmentations, normalize=True, target_size=target_size)
    val_ds = TileSegDataset(val_tiles, transforms=None, normalize=True, target_size=target_size)

    return train_ds, val_ds


def crop_tile_to_patches(tile_path, target_size=(512, 512), overlap=0.25, out_dir="/data/mcclelland/processed/training/tmp/"):
    """
    Crop a large GeoTIFF into smaller overlapping patches.

    Parameters
    ----------
    tile_path : str or Path
        Path to the source GeoTIFF (e.g. 5000x5000 px).
    target_size : tuple[int, int]
        Size (height, width) of each patch in pixels, e.g. (512, 512) or (256, 256).
    overlap : float
        Fractional overlap between patches (0–1). E.g., 0.25 → 25% overlap.
    out_dir : str or Path, optional
        Directory to save patches as GeoTIFFs. If None, patches are kept in memory (not written).

    Returns
    -------
    list
        List of either:
         - file paths to saved patch GeoTIFFs (if out_dir provided)
         - or in-memory patch dicts with keys: {"data", "transform", "path"}.
    """
    patch_h, patch_w = target_size
    step_y = int(patch_h * (1 - overlap))
    step_x = int(patch_w * (1 - overlap))

    patches = []

    tile_tuple = merge_tile_inputs(tile_path, out_dir)
    tile_path = tile_tuple[1]

    with rasterio.open(tile_path) as src:
        height, width = src.height, src.width
        profile = src.profile.copy()

        for y in range(0, height - patch_h + 1, step_y):
            for x in range(0, width - patch_w + 1, step_x):
                window = Window(x, y, patch_w, patch_h)
                transform = src.window_transform(window)
                patch = src.read(window=window)

                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    base = os.path.splitext(os.path.basename(tile_path))[0]
                    patch_name = f"{base}_x{x}_y{y}_h{patch_h}_w{patch_w}.tif"
                    patch_path = os.path.join(out_dir, patch_name)

                    profile.update({
                        "height": patch_h,
                        "width": patch_w,
                        "transform": transform
                    })
                    with rasterio.open(patch_path, "w", **profile) as dst:
                        dst.write(patch)
                    patches.append(patch_path)
                else:
                    patches.append({
                        "data": patch,
                        "transform": transform,
                        "path": tile_path,
                        "x": x,
                        "y": y
                    })

    print(
        f"[INFO] Cropped {tile_path} into {len(patches)} patches ({target_size[0]}×{target_size[1]}, overlap={overlap * 100:.0f}%)")
    return patches

def crop_function(tile_path, target_size):
    # Your function returning a list of cropped patch paths or objects
    return crop_tile_to_patches(tile_path, target_size)

def build_and_run(rgb_folder, pc_folder, vec_folder, label_folder,
                  batch_size=BATCH_SIZE, val_split=1.0 - TRAIN_TEST_SPLIT,
                  target_size=None):
    tiles = match_tile_paths(rgb_folder, pc_folder, vec_folder, label_folder)
    if len(tiles) == 0:
        raise RuntimeError("No matching tiles found. Check folder contents and tile_id extraction pattern.")

    train_ds, val_ds = prepare_train_val_datasets(
        tiles,
        train_test_split=TRAIN_TEST_SPLIT,
        detect_scene_from_filename=False,  # group by "540_5929" IDs
        target_size=(target_size, target_size),
        default_augmentations=default_augmentations,
        crop_function=crop_function
    )

    # infer input channels from first sample
    sample_img, sample_lbl, _ = train_ds[0]
    in_channels = sample_img.shape[0]
    print(f"[INFO] Inferred input channels: {in_channels}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, batch_size // 2), shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=True)

    #model = UNet(in_channels=in_channels, n_classes=NUM_CLASSES, base_filters=32, dropout=0.2)

    model = UNet(
        in_channels=in_channels,
        n_classes=NUM_CLASSES,
        encoder_type="resnet34"  # ← transfer learning ON
    )

    cfg = TrainerConfig(batch_size=batch_size, num_epochs=NUM_EPOCHS, lr=LR, weight_decay=WEIGHT_DECAY,
                        num_workers=NUM_WORKERS, device=DEVICE)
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
