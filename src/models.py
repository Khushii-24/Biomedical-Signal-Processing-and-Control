"""Model definitions and loaders.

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
#   IMAGENET_MEAN
#   IMAGENET_STD

# --- CustomCNN: four conv blocks, each followed by MaxPool2d(2).
# CHECKED by the author: loading cnn_v2_augf_baseline_s0.pth / cnn_v2_augf_defended_s0.pth into this
# architecture gives test acc 0.7847 / 0.7239 (paper: .785 / .724). The variant WITHOUT the last MaxPool
# (acc1 cell 114) gives 0.7583 / 0.6884 and is NOT the architecture of the released checkpoints.
class CustomCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))

# --- NormalizedModel: from acc6(1), cell 10  # CONFLICT: see CONFLICTS.md
class NormalizedModel(nn.Module):
    """Wraps a model so it accepts raw [0,1] images (what torchattacks expects),
    while internally normalizing with ImageNet stats before the real forward pass."""
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))


    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.model(x)

# --- _build_orig: the 13-line build() of acc1 cell 150 (aliased as _build_orig in acc6(1) cell 21 before the wrapper below)
def _build_orig(name):
    if name == "cnn":
        m = CustomCNN(4)
    elif name == "vgg":
        m = models.vgg16(weights="IMAGENET1K_V1"); m.classifier[6] = nn.Linear(4096, 4)
        for p in m.parameters(): p.requires_grad = False
        for p in list(m.features[24:].parameters()) + list(m.classifier.parameters()): p.requires_grad = True
    else:
        m = models.resnet50(weights="IMAGENET1K_V1"); m.fc = nn.Linear(2048, 4)
        for p in m.parameters(): p.requires_grad = False
        for blk in (m.layer3, m.layer4, m.fc):
            for p in blk.parameters(): p.requires_grad = True
    return NormalizedModel(m, imagenet_mean, imagenet_std).to(device)

# --- build: from acc6(1), cell 21  # CONFLICT: see CONFLICTS.md
def build(model, *a, **k):
    return relu_off(_build_orig(model, *a, **k))

# --- build_cnn: from acc7, cell 114
def build_cnn():
    return CustomCNN(num_classes=4)

# --- build_res: from acc7, cell 114
def build_res():
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(2048, 4)
    return m

# --- build_vgg: from acc7, cell 114
def build_vgg():
    m = models.vgg16(weights=None)
    m.classifier[6] = nn.Linear(4096, 4)
    return m

# --- load_w: from acc6(1), cell 50  # CONFLICT: see CONFLICTS.md
def load_w(m, f):
    w = build(m); sd = torch.load(f"{project_dir}/{f}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval(); return w

# --- load_wrapped: from acc7, cell 114
def load_wrapped(builder, filename):
    model = builder()
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    sd = ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck
    # in case the checkpoint was saved from the wrapper
    sd = {k[len('model.'):] if k.startswith('model.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd)
    wrapped = NormalizedModel(model, IMAGENET_MEAN, IMAGENET_STD).to(device).eval()
    for p in wrapped.parameters():
        p.requires_grad_(True)   # attacks need gradients w.r.t. the input only; this is harmless
    return wrapped

# --- load_ckpt: from acc7, cell 115
def load_ckpt(model, path):
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    model.to(device).eval()
    return model

# --- load_cnn: from acc7, cell 215
def load_cnn(fn):
    w = build("cnn")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    return w.eval()

# --- load_res: from acc6, cell 231  # CONFLICT: see CONFLICTS.md
def load_res(fn):
    w = build("resnet")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    return w.eval()

# --- load_vgg: from acc2, cell 233
def load_vgg(fn):
    w = build("vgg")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    return w.eval()

# --- load_v2: from acc7, cell 158
def load_v2(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval(); return w

# --- relu_off: from acc6(1), cell 21
def relu_off(w):
    for m in w.model.modules():
        if isinstance(m, nn.ReLU): m.inplace = False
    return w
