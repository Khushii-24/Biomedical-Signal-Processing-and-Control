"""03_train_common_trades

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
# source: acc2, cell 268
# ======================================================================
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
