"""Margin loss, margin PGD, strong evaluation and sweeps.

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
#   FGSM
#   PGD
#   sub_loader
#   ta

# --- margin_loss: from acc6(1), cell 12
def margin_loss(logits, y):
    true = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.masked_fill(F.one_hot(y, logits.size(1)).bool(), -1e9).max(1).values
    return other - true

# --- margin_pgd: from acc6(1), cell 12  # CONFLICT: see CONFLICTS.md
def margin_pgd(model, x, y, eps, steps=50, restarts=3):
    alpha = 2.5 * eps / steps
    best = x.clone()
    fooled = torch.zeros_like(y, dtype=torch.bool)
    for _ in range(restarts):
        xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
        for _ in range(steps):
            xa.requires_grad_(True)
            g, = torch.autograd.grad(margin_loss(model(xa), y).sum(), xa)
            xa = xa.detach() + alpha * g.sign()
            xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
        with torch.no_grad():
            wrong = model(xa).argmax(1) != y
        upd = wrong & ~fooled
        best[upd] = xa[upd]
        fooled |= wrong
    return best.detach()

# --- margin_pgd_train: from acc6(1), cell 12
def margin_pgd_train(w, x, y, eps, steps=10):
    alpha = 2.5 * eps / steps
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        g, = torch.autograd.grad(margin_loss(w(xa), y).sum(), xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()

# --- strong_eval: from acc6(1), cell 12
def strong_eval(wrapped, loader, eps):
    """Per-attack accuracy + per-image worst case over the attacks."""
    wrapped.eval()
    names = ["PGD50_CE", "APGD_DLR", "Margin_PGD"]
    ok = {n: 0 for n in names}; worst = 0; n_tot = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        alive = torch.ones_like(y, dtype=torch.bool)
        if eps == 0:
            with torch.no_grad():
                c = wrapped(x).argmax(1) == y
            for n in names: ok[n] += c.sum().item()
            alive &= c
        else:
            advs = {
                "PGD50_CE":   ta.PGD(wrapped, eps=eps, alpha=2.5*eps/50, steps=50, random_start=True)(x, y),
                "APGD_DLR":   ta.APGD(wrapped, norm='Linf', eps=eps, steps=50, n_restarts=1, loss='dlr')(x, y),
                "Margin_PGD": margin_pgd(wrapped, x, y, eps),
            }
            for n, xa in advs.items():
                with torch.no_grad():
                    c = wrapped(xa).argmax(1) == y
                ok[n] += c.sum().item()
                alive &= c
        worst += alive.sum().item(); n_tot += y.numel()
    row = {n: ok[n] / n_tot for n in names}
    row["worst_case"] = worst / n_tot
    return row

# --- run_sweep: from acc6(1), cell 12
def run_sweep(name, wrapped, eps_list=(0, 1, 2, 4, 8, 16, 32)):
    out_path = f"{project_dir}/strong_sweep_{name}.csv"
    done = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame()
    rows = done.to_dict('records'); done_eps = set(done['eps_255']) if len(done) else set()
    snap = copy.deepcopy(wrapped.model.state_dict())
    for e in eps_list:
        if e in done_eps: continue
        wrapped.model.load_state_dict(snap); wrapped.eval()
        h0 = bn_hash(wrapped)
        r = strong_eval(wrapped, sub_loader, e / 255)
        drift = bn_hash(wrapped) != h0
        r.update(model=name, eps_255=e, bn_drift=drift); rows.append(r)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(name, e, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, "| BN drift:", drift)
    wrapped.model.load_state_dict(snap); wrapped.eval()
    return pd.DataFrame(rows)

# --- evaluate_attack: from acc7, cell 110
def evaluate_attack(wrapped_model, loader, attack_type, eps):
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        attack = FGSM(wrapped_model, eps=eps) if attack_type == "FGSM" \
            else PGD(wrapped_model, eps=eps, alpha=eps/4, steps=10)
        adv = attack(images, labels)
        with torch.no_grad():
            correct += (wrapped_model(adv).argmax(1) == labels).sum().item()
        total += labels.size(0)
    return correct / total

# --- evaluate_clean: from acc7, cell 92
def evaluate_clean(wrapped_model, loader):
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = wrapped_model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

# --- evaluate_random_noise: from acc7, cell 93
def evaluate_random_noise(wrapped_model, loader, eps):
    """Adds random noise of the same magnitude as the attack budget, no gradient-based attack."""
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        noise = (torch.rand_like(images) * 2 - 1) * eps  # uniform noise in [-eps, eps]
        noisy_images = torch.clamp(images + noise, 0, 1)
        with torch.no_grad():
            preds = wrapped_model(noisy_images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total

# --- random_noise_accuracy: from acc7, cell 66
def random_noise_accuracy(wrapped_model, loader, eps):
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            noise = (torch.rand_like(images) * 2 - 1) * eps  # uniform noise in [-eps, eps]
            perturbed = torch.clamp(images + noise, 0, 1)
            preds = wrapped_model(perturbed).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

# --- clean_and_margin: from acc2, cell 261
def clean_and_margin(w, loader, eps=4/255, steps=20):
    c = a = n = 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda(); w.eval()
        xa = margin_pgd_train(w, x, y, eps, steps=steps)
        with torch.no_grad(): c += (w(x).argmax(1) == y).sum().item(); a += (w(xa).argmax(1) == y).sum().item(); n += len(y)
    return round(c/n, 4), round(a/n, 4)
