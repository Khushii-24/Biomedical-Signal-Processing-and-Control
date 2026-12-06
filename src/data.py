"""Datasets and loaders.

AUTO-EXTRACTED from the Colab notebooks used for the paper. Functions are copied verbatim
(final definition kept; see CONFLICTS.md). They were NOT re-run as a package: they rely on
notebook-level globals (see the list below) that config.py / the scripts must provide.
Only Drive/Colab paths were replaced by the project_dir variable from config.py.
"""
import os, copy, gc as pygc, glob, json, math, random, time, hashlib, functools
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models, transforms
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from config import *   # project_dir, DATA_DIR, OUT_DIR, device, CLASSES, CMAP, imagenet_mean/std, TAG

# Notebook globals these functions expect but do not define (must come from the calling script):
#   Image
#   base_path
#   class_to_idx
#   imagenet_mean_t
#   imagenet_std_t
#   sets
#   transform

# --- KidneyCTDataset: from acc6(1), cell 4
class KidneyCTDataset(Dataset):
    def __init__(self, df, base_path, class_to_idx, transform):
        self.df = df.reset_index(drop=True)
        self.base_path = base_path
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.base_path, row['Class'], row['image_id'] + ".jpg")
        image = Image.open(img_path).convert("L")  # grayscale load
        image = self.transform(image)
        label = self.class_to_idx[row['Class']]
        return image, label

# --- RawKidneyDataset: from acc6(1), cell 11
class RawKidneyDataset(torch.utils.data.Dataset):
    def __init__(self, df, base_path, transform):
        self.df = df.reset_index(drop=True)
        self.base_path = base_path
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.base_path, row['Class'], row['image_id'] + ".jpg")
        img = Image.open(img_path).convert("RGB")
        label = class_to_idx[row['Class']]
        return self.transform(img), label

# --- make_train_loader: from acc6(1), cell 13  # CONFLICT: see CONFLICTS.md
def make_train_loader(seed):                     # AUGMENTED, defined after Cell A
    g = torch.Generator().manual_seed(seed)
    return DataLoader(sets["train_aug"], batch_size=32, shuffle=True, generator=g, num_workers=2)

# --- load_image_for_cam: from acc7, cell 51
def load_image_for_cam(row):
    img_path = os.path.join(base_path, row['Class'], row['image_id'] + ".jpg")
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    rgb_img = np.array(img).astype(np.float32) / 255.0  # 0-1 range, for overlay
    input_tensor = transform(img).unsqueeze(0).to(device)  # normalized, for the model
    return rgb_img, input_tensor

# --- normalize_batch: from acc7, cell 71
def normalize_batch(x):
    return (x - imagenet_mean_t) / imagenet_std_t
