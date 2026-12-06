"""04_eval_accuracy

CODE USED TO PRODUCE the results, assembled from the Colab notebooks. NOT RUN AS A SCRIPT and not tested outside Colab.
Cells are in notebook order, de-duplicated, with Colab shell/Drive lines removed. Each cell is marked with its source
(notebook, cell index). Cells may rely on state created by earlier cells or by other scripts, and some cells are
exploratory or repeated with other seeds/arguments. See CONFLICTS.md and the README.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from config import *
from models import *
from data import *
from train import *
from attacks import *
from eval_sweep import *
from gradcam import *

# ======================================================================
# source: acc1, cell 151
# ======================================================================
import functools, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix
torch.load = functools.partial(torch.load, weights_only=False)   # our own files only

BASE = "ct_kidney_data/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
CMAP = {"Normal": 0, "Cyst": 1, "Tumor": 2, "Stone": 3}
raw_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
aug_tf = transforms.Compose([transforms.Resize((224, 224)),
                             transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                             transforms.RandomHorizontalFlip(), transforms.ToTensor()])

dfs = {s: pd.read_csv(f"{project_dir}/{s}_split_v2.csv").reset_index(drop=True) for s in ["train", "val", "test"]}
sets = {s: RawKidneyDataset(d, BASE, raw_tf) for s, d in dfs.items()}
sets["train_aug"] = RawKidneyDataset(dfs["train"], BASE, aug_tf)
val_loader_v2  = DataLoader(sets["val"],  batch_size=32, shuffle=False, num_workers=2)
test_loader_v2 = DataLoader(sets["test"], batch_size=32, shuffle=False, num_workers=2)

def make_train_loader(seed):                     # AUGMENTED, defined after Cell A
    g = torch.Generator().manual_seed(seed)
    return DataLoader(sets["train_aug"], batch_size=32, shuffle=True, generator=g, num_workers=2)

# test helpers
Y = dfs["test"].Class.map(CMAP).values; G = dfs["test"].group.values
@torch.no_grad()
def predict(w, loader):
    w.eval(); P = []
    for x, y in loader: P.append(w(x.to(device)).argmax(1).cpu())
    return torch.cat(P).numpy()

def cluster_boot(P, Y, G, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(G); idx = [np.where(G == g)[0] for g in ug]
    corr = np.array([(P[i] == Y[i]).sum() for i in idx]); tot = np.array([len(i) for i in idx])
    tc = np.array([((P[i] == Y[i]) & (Y[i] == 2)).sum() for i in idx]); tn = np.array([(Y[i] == 2).sum() for i in idx])
    A, T = [], []
    for _ in range(n):
        s = rng.integers(0, len(ug), len(ug)); A.append(corr[s].sum() / tot[s].sum())
        if tn[s].sum() > 0: T.append(tc[s].sum() / tn[s].sum())
    return np.percentile(A, [2.5, 97.5]), np.percentile(T, [2.5, 97.5])

def eval_ckpt(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval()
    P = predict(w, test_loader_v2); acc = (P == Y).mean(); rec = [(P[Y == c] == c).mean() for c in range(4)]
    ci_a, ci_t = cluster_boot(P, Y, G)
    print(f"{filename} (epoch {ck.get('epoch')})  TEST acc {acc:.4f}  CI [{ci_a[0]:.3f}, {ci_a[1]:.3f}]")
    print("  recall:", {CLASSES[c]: round(float(r), 3) for c, r in enumerate(rec)}, f"| Tumor CI [{ci_t[0]:.3f}, {ci_t[1]:.3f}]")
    print(confusion_matrix(Y, P)); return w

a = sets["train_aug"][0][0]; b = sets["train_aug"][0][0]
print("augmentation active:", not torch.equal(a, b))     # must print True

# ======================================================================
# source: acc1, cell 156
# ======================================================================
def eval_ckpt(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval()
    P = predict(w, test_loader_v2)
    acc = (P == Y).mean(); rec = [(P[Y == c] == c).mean() for c in range(4)]
    ci_a, ci_t = cluster_boot(P, Y, G)
    print(f"{filename} (epoch {ck.get('epoch')})")
    print(f"  TEST acc {acc:.4f}  CI [{ci_a[0]:.3f}, {ci_a[1]:.3f}]")
    print("  recall:", {CLASSES[c]: round(float(r), 3) for c, r in enumerate(rec)}, f"| Tumor CI [{ci_t[0]:.3f}, {ci_t[1]:.3f}]")
    print(confusion_matrix(Y, P)); return w

cnn_b0 = eval_ckpt("cnn", "cnn_v2_aug2_baseline_s0.pth")

# ======================================================================
# source: acc1, cell 157
# ======================================================================
assert not torch.equal(sets["train_aug"][0][0], sets["train_aug"][0][0]), "augmentation is OFF, stop"

TAG = "_augf"
cnn_b0 = train_baseline("cnn", seed=0, epochs=30, lr=3e-4)
eval_ckpt("cnn", "cnn_v2_augf_baseline_s0.pth")

cnn_d0 = adversarial_train("cnn", seed=0, epochs=25, lr=1e-4)
eval_ckpt("cnn", "cnn_v2_augf_defended_s0.pth")

# ======================================================================
# source: acc1, cell 160
# ======================================================================
TAG = "_augf"
cnn_d0_cw = adversarial_train_v3("cnn", seed=0, epochs=25, lr=1e-4, variant="cw")
_ = eval_ckpt("cnn", "cnn_v2_augf_defended_cw_s0.pth")

# ======================================================================
# source: acc1, cell 162
# ======================================================================
def grad_check(wrapped, loader, n_batches=2):
    wrapped.eval()
    stats = []
    for i, (x, y) in enumerate(loader):
        if i >= n_batches: break
        x, y = x.to(device).requires_grad_(True), y.to(device)
        logits = wrapped(x)
        loss = F.cross_entropy(logits, y, reduction='sum')
        g, = torch.autograd.grad(loss, x)
        per_img_max = g.flatten(1).abs().max(1).values
        stats.append((per_img_max.min().item(), per_img_max.median().item(),
                      (g == 0).float().mean().item(),
                      logits.std().item(),
                      logits.softmax(1).max(1).values.mean().item()))
    s = torch.tensor(stats).mean(0).tolist()
    print(f"min max|g|: {s[0]:.2e} | median max|g|: {s[1]:.2e} | "
          f"zero-frac: {s[2]:.3f} | logit std: {s[3]:.2f} | "
          f"mean max-softmax: {s[4]:.4f}")
TAG = "_augf"
vgg_b0 = train_baseline("vgg", seed=0, epochs=10, lr=1e-5)
_ = eval_ckpt("vgg", "vgg_v2_augf_baseline_s0.pth")
grad_check(vgg_b0, test_loader_v2)

# ======================================================================
# source: acc1, cell 169
# ======================================================================
import time
TAG = "_augf"
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)

assert getattr(sub_loader.dataset, "dataset", None) is sets["test"], "sub_loader is NOT the new test subset, rebuild it"

t0 = time.time()
vgg_d0 = adversarial_train_v3("vgg", seed=0, epochs=10, lr=1e-5, variant="plain", warmup=1, use_cw=False)
print(f"VGG16 defense took {(time.time() - t0) / 60:.1f} min")
val_report("VGG16 plain", vgg_d0)
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_s0.pth")

# ======================================================================
# source: acc1, cell 175
# ======================================================================
import time
TAG = "_augf"
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]
t0 = time.time()
vgg_d0 = adversarial_train_v3("vgg", seed=0, epochs=10, lr=3e-5, variant="plain_lr3e5", warmup=1, use_cw=False)
print(f"{(time.time()-t0)/60:.1f} min")
val_report("VGG16 plain lr3e-5", vgg_d0)
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s0.pth")

# ======================================================================
# source: acc1, cell 176
# ======================================================================
gi = torch.randperm(len(sets["val"]), generator=torch.Generator().manual_seed(0))[:512].tolist()

val_sub = DataLoader(Subset(sets["val"], gi), batch_size=32, shuffle=False)

def per_class_robust(w, loader, eps):
    w.eval(); Pc, Pa, T = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        xa = margin_pgd(w, x, y, eps)
        with torch.no_grad():
            Pc.append(w(x).argmax(1).cpu()); Pa.append(w(xa).argmax(1).cpu())
        T.append(y.cpu())
    Pc, Pa, T = [torch.cat(v).numpy() for v in (Pc, Pa, T)]
    rc = [(Pc[T == c] == c).mean() for c in range(4)]
    ra = [(Pa[T == c] == c).mean() for c in range(4)]
    return rc, ra
def val_report(nm, m):
    for e in [2, 4]:
        rc, ra = per_class_robust(m, val_sub, e / 255)
        print(f"VAL {nm} eps={e}/255 | clean {fmt(rc)} (bal {np.mean(rc):.3f}) | robust {fmt(ra)} (bal {np.mean(ra):.3f})")
val_report("VGG16 plain lr3e-5", vgg_d0)
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s0.pth")

# ======================================================================
# source: acc1, cell 181
# ======================================================================
import time
TAG = "_augf"
# pitfall 1: confirm the augmented loader is active
print("augmentation active:", sets["train_aug"] is not None)  # or whatever your check cell prints
t0 = time.time()
res_b0 = train_baseline("resnet", seed=0, epochs=15, lr=1e-4)
print(f"ResNet50 baseline took {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s0.pth")

# ======================================================================
# source: acc1, cell 182
# ======================================================================
TAG = "_augf"
t0 = time.time()
res_d0 = adversarial_train_v3("resnet", seed=0, epochs=10, lr=3e-5, variant="plain", warmup=1, use_cw=False)
print(f"{(time.time()-t0)/60:.1f} min")
val_report("ResNet50 plain", res_d0)
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s0.pth")

# ======================================================================
# source: acc1, cell 185
# ======================================================================
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s0.pth")

# ======================================================================
# source: acc1, cell 191
# ======================================================================
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s0.pth")
res_b0 = build("resnet")
res_b0.model.load_state_dict(torch.load(f"{project_dir}/resnet_v2_augf_baseline_s0.pth",
                             map_location=device, weights_only=False)["model_state_dict"])
res_b0.eval()
print("subset clean:", acc_on(sub_loader, res_b0))
run_sweep("RES_v2_base_s0", res_b0)

# ======================================================================
# source: acc1, cell 201
# ======================================================================
import time, functools, torch
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"
t0 = time.time()
_ = adversarial_train_v3("vgg", seed=1, epochs=10, lr=3e-5, variant="plain_lr3e5", warmup=1, use_cw=False, resume=False)
print(f"VGG16 defense s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s1.pth")

# ======================================================================
# source: acc1, cell 214
# ======================================================================
import time, functools, torch, os
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"

# guard: never overwrite
for p in ["vgg_v2_augf_baseline_s2.pth", "vgg_v2_augf_defended_plain_lr3e5_s2.pth"]:
    assert not os.path.exists(os.path.join(project_dir, p)), p

# 1) baseline s2 (use the SAME call you used for vgg s0/s1)
t0 = time.time()
_ = train_baseline("vgg", 2, epochs=10, lr=1e-5)   # FIXED: added epochs and lr
print(f"VGG16 baseline s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_baseline_s2.pth")

# 2) defense s2 (run as a separate cell so a cut doesn't lose the baseline)
t0 = time.time()
_ = adversarial_train_v3("vgg", 2, 10, lr=3e-5, variant="plain_lr3e5", warmup=1, use_cw=False)
print(f"VGG16 defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s2.pth")

# ======================================================================
# source: acc1, cell 215
# ======================================================================
t0 = time.time()
_ = adversarial_train_v3("vgg", 2, 10, lr=3e-5, variant="plain_lr3e5", warmup=1, use_cw=False)
print(f"VGG16 defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s2.pth")

# ======================================================================
# source: acc1, cell 223
# ======================================================================
import sys
# Override dfs['test'] column if needed to guarantee 'class' lowercase exists for eval_ckpt2
if 'Class' in dfs['test'].columns and 'class' not in dfs['test'].columns:
    dfs['test'] = dfs['test'].rename(columns={'Class': 'class'})

_ = eval_ckpt2("cnn", "cnn_v2_augf_rand_baseline_s0.pth", "preds_rand_cnn_baseline_s0")

# ======================================================================
# source: acc2, cell 207
# ======================================================================
import time
TAG = "_augf"
t0 = time.time()
_ = train_baseline("cnn", seed=1, epochs=30, lr=3e-4)
print(f"CNN baseline s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_baseline_s1.pth")

# ======================================================================
# source: acc2, cell 208
# ======================================================================
import time
TAG = "_augf"
t0 = time.time()
_ = adversarial_train("cnn", seed=1, epochs=25, lr=1e-4, resume=False)
print(f"CNN defense s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_defended_s1.pth")

# ======================================================================
# source: acc2, cell 210
# ======================================================================
import time
TAG = "_augf"
print("augmentation active:", sets["train_aug"] is not None)
t0 = time.time()
_ = train_baseline("resnet", seed=1, epochs=15, lr=1e-4)
print(f"ResNet50 baseline s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s1.pth")

# ======================================================================
# source: acc2, cell 211
# ======================================================================
t0 = time.time()
res_d1 = adversarial_train_v3("resnet", seed=1, epochs=10, lr=3e-5, variant="plain", warmup=1, use_cw=False, resume=False)
print(f"{(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s1.pth")

# ======================================================================
# source: acc2, cell 218
# ======================================================================
import time, functools, torch
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"
t0 = time.time()
_ = train_baseline(  epochs=10, lr=1e-5)
print(f"VGG16 baseline s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_baseline_s1.pth")

# ======================================================================
# source: acc2, cell 220
# ======================================================================
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s1.pth")

# ======================================================================
# source: acc2, cell 251
# ======================================================================
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

# Redefine eval_ckpt2 to fix the KeyError ('class' -> 'Class')
def eval_ckpt2(model, fname, tag_out):
    assert len(sets["test"]) == 1746
    # Fix: Use capital 'Class' to match our DataFrame schema
    y = dfs["test"]["Class"].map(CMAP).values
    g = dfs["test"]["group"].values
    print("counts N/C/T/S:", [int((y == k).sum()) for k in range(4)])     # random split must be 732/481/334/199
    w = build(model)
    sd = torch.load(f"{project_dir}/{fname}", map_location="cuda")
    w.model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd)
    w.model.cuda().eval()
    dl = DataLoader(sets["test"], batch_size=64, shuffle=False, num_workers=2)
    P = []
    with torch.no_grad():
        for x, _ in dl:
            P.append(w(x.cuda()).argmax(1).cpu().numpy())
    P = np.concatenate(P)
    acc = (P == y).mean(); rec = [(P[y == k] == k).mean() for k in range(4)]
    print(model, fname, "acc %.4f" % acc, "recall N/C/T/S", np.round(rec, 3), "bal acc %.4f" % balanced_accuracy_score(y, P))
    print(confusion_matrix(y, P))
    rng = np.random.default_rng(0); u = np.unique(g); idx = {k: np.where(g == k)[0] for k in u}; A, B = [], []
    for _ in range(2000):
        ii = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        A.append((P[ii] == y[ii]).mean()); B.append(balanced_accuracy_score(y[ii], P[ii]))
    print("acc CI", np.percentile(A, [2.5, 97.5]).round(3), "bal acc CI", np.nanpercentile(B, [2.5, 97.5]).round(3))
    pd.DataFrame(dict(test_idx=np.arange(len(y)), y=y, pred=P, cluster=g)).to_csv(f"{project_dir}/{tag_out}.csv", index=False)

# Run the evaluation with the corrected function
_ = eval_ckpt2("cnn", "cnn_v2_augf_rand_baseline_s0.pth", "preds_rand_cnn_baseline_s0")

# ======================================================================
# source: acc2, cell 255
# ======================================================================
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, recall_score
import warnings; warnings.filterwarnings("ignore", message="y_pred contains classes")

def eval_ckpt2(model, fname, seed=0, n_boot=1000):
    assert "rand" in fname, "checkpoint name must contain 'rand'"
    rand_guard()
    dte = pd.read_csv(f"{project_dir}/split_rand_test.csv").reset_index(drop=True)
    cc = "class" if "class" in dte.columns else "Class"
    y = dte[cc].map(CMAP).values; g = dte[GC].values
    cnt = [int((y == k).sum()) for k in range(4)]
    print("counts N/C/T/S:", cnt)
    assert cnt == [732, 481, 334, 199], cnt          # Normal, Cyst, Tumor, Stone order from CMAP

    ds = RawKidneyDataset(dte, BASE, raw_tf)
    w = build(model)                                  # VERIFY: wrapper with .model
    sd = torch.load(f"{project_dir}/{fname}", map_location="cuda")
    w.model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd)
    w.model.cuda().eval()

    P = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=64, shuffle=False, num_workers=2):
            P.append(w(x.cuda()).argmax(1).cpu().numpy())
    P = np.concatenate(P)

    acc = (P == y).mean()
    rec = recall_score(y, P, labels=[0, 1, 2, 3], average=None, zero_division=0)
    bal = balanced_accuracy_score(y, P)

    # cluster bootstrap on group
    rng = np.random.default_rng(0)
    cl = np.unique(g); idx_by = {c: np.where(g == c)[0] for c in cl}
    A, B = [], []
    for _ in range(n_boot):
        ii = np.concatenate([idx_by[c] for c in rng.choice(cl, len(cl), replace=True)])
        A.append((P[ii] == y[ii]).mean()); B.append(balanced_accuracy_score(y[ii], P[ii]))
    ci_a = np.percentile(A, [2.5, 97.5]); ci_b = np.percentile(B, [2.5, 97.5])

    print(f"{model} {fname} acc {acc:.4f} CI {ci_a.round(3)} | bal acc {bal:.4f} CI {ci_b.round(3)}")
    print("recall N/C/T/S", rec.round(3))
    from sklearn.metrics import confusion_matrix
    print(confusion_matrix(y, P, labels=[0, 1, 2, 3]))

    out = f"{project_dir}/preds_rand_{model}_baseline_s{seed}.csv"
    assert not os.path.exists(out), f"exists, rename first: {out}"
    pd.DataFrame({"test_idx": np.arange(len(y)), "y": y, "pred": P, "cluster": g}).to_csv(out, index=False)
    del w; torch.cuda.empty_cache()
    return acc, rec, bal

eval_ckpt2("cnn", "cnn_v2_augf_rand_baseline_s0.pth")

# ======================================================================
# source: acc2, cell 258
# ======================================================================
eval_ckpt2("vgg", "vgg_v2_augf_rand_baseline_s0.pth")

# ======================================================================
# source: acc2, cell 259
# ======================================================================
eval_ckpt2("resnet", "resnet_v2_augf_rand_baseline_s0.pth")

# ======================================================================
# source: acc3, cell 212
# ======================================================================
import time, functools, torch, os
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"

for p in ["cnn_v2_augf_baseline_s2.pth", "cnn_v2_augf_defended_s2.pth"]:
    assert not os.path.exists(os.path.join(project_dir, p)), p

t0 = time.time()
_ = train_baseline("cnn", 2, epochs=30, lr=3e-4)
print(f"CNN baseline s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_baseline_s2.pth")

# ======================================================================
# source: acc3, cell 213
# ======================================================================
t0 = time.time()
_ = adversarial_train("cnn", 2, epochs=25, lr=1e-4)   # no variant argument; gate at ep 1
print(f"CNN defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_defended_s2.pth")

# ======================================================================
# source: acc3, cell 217
# ======================================================================
t0 = time.time()
_ = train_baseline("resnet", 2, epochs=15, lr=1e-4)   # VERIFY: same call as your resnet s0/s1 baseline
print(f"ResNet50 baseline s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s2.pth")

# ======================================================================
# source: acc3, cell 218
# ======================================================================
t0 = time.time()
_ = adversarial_train_v3("resnet", 2, 10, lr=3e-5, variant="plain", warmup=1, use_cw=False)
print(f"ResNet50 defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s2.pth")

# ======================================================================
# source: acc5(1), cell 10
# ======================================================================
def set_bn_eval(module):
    """Only forces eval() on BatchNorm layers whose own params are frozen —
    lets unfrozen layers (like layer4 here) update their BN stats normally."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()
import torch, torch.nn.functional as F, pandas as pd, os
import torchattacks as ta
from torch.utils.data import Subset, DataLoader

# Fixed 500-image subset of the test set (seeded, saved so it stays identical)
sub_path = f"{project_dir}/strong_attack_subset_idx.pt"
if os.path.exists(sub_path):
    sub_idx = torch.load(sub_path)
else:
    g = torch.Generator().manual_seed(0)
    sub_idx = torch.randperm(len(raw_test_loader.dataset), generator=g)[:500].tolist()
    torch.save(sub_idx, sub_path)
sub_loader = DataLoader(Subset(raw_test_loader.dataset, sub_idx), batch_size=32, shuffle=False)

def margin_loss(logits, y):
    true = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.masked_fill(F.one_hot(y, logits.size(1)).bool(), -1e9).max(1).values
    return other - true                      # attacker maximizes this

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

import copy, hashlib
def bn_hash(m):
    h = hashlib.md5()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            h.update(mod.running_mean.cpu().numpy().tobytes()); h.update(mod.running_var.cpu().numpy().tobytes())
    return h.hexdigest()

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
def eval_ckpt(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval()
    P = predict(w, test_loader_v2)
    acc = (P == Y).mean(); rec = [(P[Y == c] == c).mean() for c in range(4)]
    ci_a, ci_t = cluster_boot(P, Y, G)
    print(f"{filename} (epoch {ck.get('epoch')})")
    print(f"  TEST acc {acc:.4f}  CI [{ci_a[0]:.3f}, {ci_a[1]:.3f}]")
    print("  recall:", {CLASSES[c]: round(float(r), 3) for c, r in enumerate(rec)}, f"| Tumor CI [{ci_t[0]:.3f}, {ci_t[1]:.3f}]")
    print(confusion_matrix(Y, P)); return w

# ======================================================================
# source: acc6(1), cell 28
# ======================================================================
import pandas as pd, numpy as np, os
P = project_dir
files = ["resnet_collapse_diag_v2.csv", "master_accuracy_mean_sd.csv", "master_accuracy_recall_3seeds.csv",
         "gradcampp_stats_v2.csv", "shortcut_classifiers_v2.csv", "shortcut_classifiers_v3_fixedmask.csv",
         "shortcut_2c_stats_v1.csv"]
for f in files:
    p = f"{P}/{f}"
    if not os.path.exists(p): print("MISSING", f, "\n"); continue
    d = pd.read_csv(p); print(f, d.shape, list(d.columns)); print(d.head(3).to_string(), "\n")
print("release/:", sorted(os.listdir(f"{P}/release")) if os.path.isdir(f"{P}/release") else "MISSING")

# ======================================================================
# source: acc6(1), cell 29
# ======================================================================
# 3: collapse diagnostic table
c = pd.read_csv(f"{P}/resnet_collapse_diag_v2.csv")
print(c.to_string())
c.to_csv(f"{P}/table_collapse_diag_v2.csv", index=False)

# 4: mean ± SD (n-1) over 3 seeds, descriptive
a = pd.read_csv(f"{P}/master_accuracy_mean_sd.csv")
print(a.to_string())
a.to_csv(f"{P}/table_accuracy_mean_sd_v2.csv", index=False)
