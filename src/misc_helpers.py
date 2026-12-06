"""Remaining helpers (loading, saving, old single-use cells).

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
#   LAB
#   OUT
#   S
#   plt
#   results_path

# --- file_hash: from acc7, cell 20
def file_hash(filepath):
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

# --- g: from acc7, cell 199
def g(m,k,s,e):
    r = S[(S.model==m)&(S.kind==k)&(S.seed==s)&(S.eps==e)].worst
    return 100*r.iloc[0] if len(r) else np.nan

# --- get_hashes: from acc7, cell 20
def get_hashes(df, base_path):
    hashes = {}
    for _, row in df.iterrows():
        img_path = os.path.join(base_path, row['Class'], row['image_id'] + ".jpg")
        h = file_hash(img_path)
        hashes[h] = hashes.get(h, 0) + 1
    return hashes

# --- ld: from acc7, cell 200  # CONFLICT: see CONFLICTS.md
def ld(path, seed):
    x = pd.read_csv(path); x["seed"] = seed
    x["y"] = x.cls.map(LAB); x["cc"] = x.clean_pred == x.y
    x["collapsed"] = x["spearman"].isna() if "collapsed" not in x else x["collapsed"]
    return x[x.tier == "shared"]

# --- load: from acc7, cell 206
def load(path, seed):
    x = pd.read_csv(path); x["seed"] = seed
    x["y"] = x.cls.map(LAB); assert x.y.notna().all()
    x["collapsed"] = x["spearman"].isna() if "collapsed" not in x else x["collapsed"]
    x["cc"] = x.clean_pred == x.y
    return x[x.tier == "shared"]

# --- save: from acc6(1), cell 42
def save(df, name):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    print(f"\n== {name} ==\n", df.to_string(index=False))

# --- save_result: from acc7, cell 60
def save_result(model_name, attack_name, eps, acc):
    global attack_df
    new_row = pd.DataFrame([{'Model': model_name, 'Attack': attack_name, 'Epsilon': round(eps, 4), 'Accuracy': acc}])
    attack_df = pd.concat([attack_df, new_row], ignore_index=True)
    attack_df.to_csv(results_path, index=False)

# --- savefig: from acc6(1), cell 42
def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.savefig(f"{OUT}/{name}.pdf")
    plt.show()

# --- show: from acc7, cell 202
def show(ax, img, cam=None, title="", collapsed=False):
    im = img[0].permute(1,2,0).cpu().numpy() if img.shape[1] == 3 else img[0,0].cpu().numpy()
    ax.imshow(im.clip(0,1), cmap="gray")
    if cam is not None and not collapsed: ax.imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.set_title(title + ("\n(collapsed)" if collapsed else ""), fontsize=8); ax.axis("off")

# --- vs: from acc7, cell 223  # CONFLICT: see CONFLICTS.md
def vs(name, tag):
    path = f"{project_dir}/{name}_v2{tag}_baseline_s0.pth"
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=False)["val_score"]
