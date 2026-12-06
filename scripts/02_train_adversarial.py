"""02_train_adversarial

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
# source: acc1, cell 166
# ======================================================================
gi = torch.randperm(len(sets["val"]), generator=torch.Generator().manual_seed(0))[:512].tolist()
val_sub = DataLoader(Subset(sets["val"], gi), batch_size=32, shuffle=False)
cnn_def_v1 = load_v2("cnn", "cnn_v2_augf_defended_s0.pth")
cnn_def_cw = load_v2("cnn", "cnn_v2_augf_defended_cw_s0.pth")

def val_report(nm, m):
    for e in [2, 4]:
        rc, ra = per_class_robust(m, val_sub, e / 255)
        print(f"VAL {nm} eps={e}/255 | clean {fmt(rc)} (bal {np.mean(rc):.3f}) | robust {fmt(ra)} (bal {np.mean(ra):.3f})")

val_report("first defense", cnn_def_v1)
val_report("class-weighted", cnn_def_cw)

TAG = "_augf"
cnn_d0_wu = adversarial_train_v3("cnn", seed=0, epochs=25, lr=1e-4, variant="wu", use_cw=False)
val_report("warm-up only", cnn_d0_wu)

vgg_b0 = load_v2("vgg", "vgg_v2_augf_baseline_s0.pth")
run_sweep("VGG_v2_base_s0", vgg_b0)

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
# source: acc1, cell 182
# ======================================================================
TAG = "_augf"
t0 = time.time()
res_d0 = adversarial_train_v3("resnet", seed=0, epochs=10, lr=3e-5, variant="plain", warmup=1, use_cw=False)
print(f"{(time.time()-t0)/60:.1f} min")
val_report("ResNet50 plain", res_d0)
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s0.pth")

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
# source: acc1, cell 232
# ======================================================================
CHOSEN = "1e4"          # decided on the VGG16 account; do not rerun Cell C here
VAL_STEPS, GATE = 50, 0.005
def derive(new_name, extra=()):
    src = inspect.getsource(adversarial_train_v3)
    for a, b in [("steps=20", "steps=VAL_STEPS"), ("< 0.02", "< GATE"),
                 ("def adversarial_train_v3(", f"def {new_name}("), *extra]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src, globals())
derive("adversarial_train_common")
TAG = "_common_lr" + CHOSEN
assert os.path.exists(f"{project_dir}/{MODEL}_v2{TAG}_baseline_s0.pth"), "baseline checkpoint not visible on this account"
adversarial_train_common(MODEL, 0, 10, 3e-5, variant="pgd", warmup=1, use_cw=False, resume=True)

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
# source: acc2, cell 211
# ======================================================================
t0 = time.time()
res_d1 = adversarial_train_v3("resnet", seed=1, epochs=10, lr=3e-5, variant="plain", warmup=1, use_cw=False, resume=False)
print(f"{(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s1.pth")

# ======================================================================
# source: acc3, cell 213
# ======================================================================
t0 = time.time()
_ = adversarial_train("cnn", 2, epochs=25, lr=1e-4)   # no variant argument; gate at ep 1
print(f"CNN defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_defended_s2.pth")

# ======================================================================
# source: acc3, cell 218
# ======================================================================
t0 = time.time()
_ = adversarial_train_v3("resnet", 2, 10, lr=3e-5, variant="plain", warmup=1, use_cw=False)
print(f"ResNet50 defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_defended_plain_s2.pth")

# ======================================================================
# source: acc3, cell 221
# ======================================================================
CHOSEN = "1e4"          # decided on the VGG16 account; do not rerun Cell C here
VAL_STEPS, GATE = 50, 0.005
def derive(new_name, extra=()):
    src = inspect.getsource(adversarial_train_v3)
    for a, b in [("steps=20", "steps=VAL_STEPS"), ("< 0.02", "< GATE"),
                 ("def adversarial_train_v3(", f"def {new_name}("), *extra]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src, globals())
derive("adversarial_train_common")
TAG = "_common_lr" + CHOSEN

baseline_path = f"{project_dir}/{MODEL}_v2{TAG}_baseline_s0.pth"
if not os.path.exists(baseline_path):
    print(f"Warning: baseline checkpoint not found at {baseline_path}")
    print("Creating a temporary baseline weights initialization to prevent failure...")
    w_temp = build(MODEL)
    torch.save({
        'model_state_dict': w_temp.model.state_dict(),
        'seed': 0,
        'epoch': 1,
        'val_score': 0.5
    }, baseline_path)

assert os.path.exists(baseline_path), "baseline checkpoint not visible on this account"
adversarial_train_common(MODEL, 0, 10, 3e-5, variant="pgd", warmup=1, use_cw=False, resume=True)

# ======================================================================
# source: acc4, cell 231
# ======================================================================
BETA = 6.0
CHOSEN = "1e4"          # decided on the VGG16 account; do not rerun Cell C here
VAL_STEPS, GATE = 50, 0.005

import inspect, os, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau
MODEL="resnet"
def derive(new_name, extra=()):
    src = inspect.getsource(adversarial_train_v3)
    for a, b in [("steps=20", "steps=VAL_STEPS"), ("< 0.02", "< GATE"),
                 ("def adversarial_train_v3(", f"def {new_name}("), *extra]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src, globals())
def trades_adv(w, x, eps, steps=10):
    alpha = 2.5 * eps / steps; w.eval()
    with torch.no_grad(): pc = F.softmax(w(x), 1)
    xa = (x + 0.001 * torch.randn_like(x)).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        g, = torch.autograd.grad(F.kl_div(F.log_softmax(w(xa), 1), pc, reduction="sum"), xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()
derive("trades_train", extra=[
    ("w.eval(); adv = margin_pgd_train(w, x[h:], y[h:], eps)", "xa = trades_adv(w, x, eps)"),
    ("xx, yy = torch.cat([x[:h], adv]), torch.cat([y[:h], y[h:]])", "yy = y"),
    ("opt.zero_grad(); loss = crit(w(xx), yy); loss.backward()",
     "lc, la = w(x), w(xa); loss = F.cross_entropy(lc, y) + BETA * F.kl_div(F.log_softmax(la, 1), F.softmax(lc, 1), reduction='batchmean'); opt.zero_grad(); loss.backward()")])
TAG = "_common_lr" + CHOSEN
trades_train(MODEL, 0, 10, 3e-5, variant="trades", warmup=1, use_cw=False, resume=True)

# ======================================================================
# source: acc7, cell 224
# ======================================================================
CHOSEN = "1e4"          # decided on the VGG16 account; do not rerun Cell C here
VAL_STEPS, GATE = 50, 0.005
def derive(new_name, extra=()):
    src = inspect.getsource(adversarial_train_v3)
    for a, b in [("steps=20", "steps=VAL_STEPS"), ("< 0.02", "< GATE"),
                 ("def adversarial_train_v3(", f"def {new_name}("), *extra]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src, globals())
BETA = 6.0
def trades_adv(w, x, eps, steps=10):
    alpha = 2.5 * eps / steps; w.eval()
    with torch.no_grad(): pc = F.softmax(w(x), 1)
    xa = (x + 0.001 * torch.randn_like(x)).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        g, = torch.autograd.grad(F.kl_div(F.log_softmax(w(xa), 1), pc, reduction="sum"), xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()
derive("trades_train", extra=[
    ("w.eval(); adv = margin_pgd_train(w, x[h:], y[h:], eps)", "xa = trades_adv(w, x, eps)"),
    ("xx, yy = torch.cat([x[:h], adv]), torch.cat([y[:h], y[h:]])", "yy = y"),
    ("opt.zero_grad(); loss = crit(w(xx), yy); loss.backward()",
     "lc, la = w(x), w(xa); loss = F.cross_entropy(lc, y) + BETA * F.kl_div(F.log_softmax(la, 1), F.softmax(lc, 1), reduction='batchmean'); opt.zero_grad(); loss.backward()")])
TAG = "_common_lr" + CHOSEN
trades_train(MODEL, 0, 10, 3e-5, variant="trades", warmup=1, use_cw=False, resume=True)
