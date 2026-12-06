"""Shortcut checks (body mask, descriptor features).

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
#   R
#   binary_fill_holes
#   binary_opening
#   disk
#   gaussian
#   label
#   regionprops

# --- body_mask: from acc5(1), cell 41
def body_mask(img, thr=0.04):
    m = gaussian(img, 1.0) > thr
    m = binary_opening(m, disk(2))
    lab = label(m)
    if lab.max() == 0: return m
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return binary_fill_holes(m)

# --- desc: from acc5(1), cell 30
def desc(m):
    ys, xs = np.where(m)
    if len(ys) == 0: return [np.nan] * 6
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    return [w / h, m.sum() / (w * h), m.mean(), ys.mean() / R, xs.mean() / R, np.corrcoef(m.ravel(), m[:, ::-1].ravel())[0, 1]]

# --- corner_feats: from acc5(1), cell 30
def corner_feats(g, k=20):
    ps = [g[:k, :k], g[:k, -k:], g[-k:, :k], g[-k:, -k:]]
    return np.concatenate([[p.mean(), p.std(), np.percentile(p, 10), np.percentile(p, 90)] for p in ps])

# --- f_corner: from acc5(1), cell 51
def f_corner(I, M, k=16):  # four 16x16 corner patches, 4 intensity stats each
    r = []
    for i in I:
        c = [i[:k, :k], i[:k, -k:], i[-k:, :k], i[-k:, -k:]]
        r.append(np.concatenate([[p.mean(), p.std(), p.max(), np.median(p)] for p in c]))
    return np.array(r)

# --- f_hist: from acc5(1), cell 41
def f_hist(I, M, b=16):
    return np.array([np.histogram(i[m], bins=b, range=(0, 1))[0] / max(m.sum(), 1) if m.any() else np.zeros(b) for i, m in zip(I, M)])

# --- f_mean: from acc5(1), cell 41
def f_mean(I, M):
    return np.array([[i[m].mean() if m.any() else 0.0] for i, m in zip(I, M)])

# --- f_shape: from acc5(1), cell 51
def f_shape(I, M):      # area share, bbox aspect, centroid, solidity, eccentricity
    r = []
    for m in M:
        if not m.any(): r.append(np.zeros(6)); continue
        p = regionprops(m.astype(int))[0]; h = p.bbox[2] - p.bbox[0]; w_ = p.bbox[3] - p.bbox[1]
        r.append([m.mean(), w_ / h, p.centroid[0] / 128, p.centroid[1] / 128, p.solidity, p.eccentricity])
    return np.array(r)

# --- f_sil: from acc5(1), cell 51
def f_sil(I, M):        # body silhouette only, 32x32 block mean of the mask
    return np.array([m.reshape(32, 4, 32, 4).mean((1, 3)).ravel() for m in M])
