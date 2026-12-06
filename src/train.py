"""Training loops and BN/seed utilities.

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
#   RECIPE
#   dfs
#   inspect
#   sets
#   val_loader_v2
#   val_sub

# --- set_seed: from acc6(1), cell 12
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

# --- set_bn_eval: from acc6(1), cell 12  # CONFLICT: see CONFLICTS.md
def set_bn_eval(module):
    """Only forces eval() on BatchNorm layers whose own params are frozen —
    lets unfrozen layers (like layer4 here) update their BN stats normally."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()

# --- set_train: from acc6(1), cell 12
def set_train(w):
    w.train(); set_bn_eval(w)

# --- frozen_bn_state: from acc6(1), cell 12
def frozen_bn_state(w):
    return {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in w.named_modules()
            if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters())}

# --- assert_frozen_bn: from acc6(1), cell 12
def assert_frozen_bn(w, snap):
    for n, m in w.named_modules():
        if n in snap:
            assert torch.equal(m.running_mean, snap[n][0]) and torch.equal(m.running_var, snap[n][1]), f"frozen BN drifted: {n}"

# --- bn_hash: from acc6(1), cell 12
def bn_hash(m):
    h = hashlib.md5()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            h.update(mod.running_mean.cpu().numpy().tobytes()); h.update(mod.running_var.cpu().numpy().tobytes())
    return h.hexdigest()

# --- eval_clean: from acc6(1), cell 12
def eval_clean(w, loader):
    w.eval(); P, Y = [], []
    for x, y in loader:
        P.append(w(x.to(device)).argmax(1).cpu()); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    rec = np.array([(P[Y == c] == c).mean() if (Y == c).any() else np.nan for c in range(4)])
    return (P == Y).mean(), rec

# --- fmt: from acc6(1), cell 12
def fmt(rec): return " ".join(f"{c[:3]}={r:.2f}" for c, r in zip(CLASSES, rec))

# --- train_baseline: from acc6(1), cell 12
def train_baseline(name, seed, epochs, lr):
    set_seed(seed); w = build(name)
    opt = torch.optim.Adam([p for p in w.parameters() if p.requires_grad], lr=lr)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    path = f"{project_dir}/{name}_v2{TAG}_baseline_s{seed}.pth"
    assert not os.path.exists(path), f"{path} exists, pick a new name"
    snap, loader, best = frozen_bn_state(w), make_train_loader(seed), -1
    for ep in range(epochs):
        set_train(w); tl = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = F.cross_entropy(w(x), y); loss.backward(); opt.step()
            tl += loss.item() * y.size(0); n += y.size(0)
        if ep == 0: assert_frozen_bn(w, snap)
        acc, rec = eval_clean(w, val_loader_v2); score = np.nanmean(rec)
        print(f"ep {ep+1} loss {tl/n:.4f} val acc {acc:.4f} | {fmt(rec)} | score {score:.4f}")
        if ep == epochs - 1:
            best = score
            torch.save({'model_state_dict': w.model.state_dict(), 'seed': seed, 'epoch': ep + 1, 'val_score': best}, path)
        sched.step(score)
    w.model.load_state_dict(torch.load(path, map_location=device)['model_state_dict']); w.eval()
    return w

# --- adversarial_train: from acc6(1), cell 12  # CONFLICT: see CONFLICTS.md
def adversarial_train(name, seed, epochs, lr, train_eps=(2/255, 4/255, 8/255), val_eps=4/255, clip=1.0):
    set_seed(seed); w = build(name)
    base = f"{project_dir}/{name}_v2{TAG}_baseline_s{seed}.pth"
    w.model.load_state_dict(torch.load(base, map_location=device)['model_state_dict'])
    opt = torch.optim.Adam([p for p in w.parameters() if p.requires_grad], lr=lr)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    path = f"{project_dir}/{name}_v2{TAG}_defended_s{seed}.pth"
    assert not os.path.exists(path), f"{path} exists, pick a new name"
    gi = torch.randperm(len(sets["val"]), generator=torch.Generator().manual_seed(0))[:512].tolist()
    val_adv = DataLoader(Subset(sets["val"], gi), batch_size=32, shuffle=False)
    snap, loader, best = frozen_bn_state(w), make_train_loader(seed), -1
    for ep in range(epochs):
        set_train(w); tl = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device); h = x.size(0) // 2
            eps = random.choice(train_eps)
            w.eval(); adv = margin_pgd_train(w, x[h:], y[h:], eps)
            set_train(w)
            xx, yy = torch.cat([x[:h], adv]), torch.cat([y[:h], y[h:]])
            opt.zero_grad(); loss = F.cross_entropy(w(xx), yy); loss.backward()
            nn.utils.clip_grad_norm_(w.parameters(), clip); opt.step()
            tl += loss.item() * yy.size(0); n += yy.size(0)
        if ep == 0: assert_frozen_bn(w, snap)
        acc, rec = eval_clean(w, val_loader_v2)
        w.eval(); ok = m = 0
        for xb, yb in val_adv:
            xb, yb = xb.to(device), yb.to(device)
            xa = margin_pgd_train(w, xb, yb, val_eps, steps=20)
            with torch.no_grad(): ok += (w(xa).argmax(1) == yb).sum().item()
            m += yb.numel()
        adv_acc = ok / m; score = (np.nanmean(rec) + adv_acc) / 2
        print(f"ep {ep+1} loss {tl/n:.4f} clean val {acc:.4f} | {fmt(rec)} | adv val {adv_acc:.4f} | score {score:.4f}")
        if ep == epochs - 1:
            best = score
            torch.save({'model_state_dict': w.model.state_dict(), 'seed': seed, 'epoch': ep + 1, 'val_score': best}, path)
        torch.save({'model_state_dict': w.model.state_dict(), 'epoch': ep + 1}, path.replace(".pth", "_INPROGRESS.pth"))
        if ep == 1 and adv_acc < 0.02:
            raise RuntimeError("GATE: adversarial val accuracy ~0 after epoch 2, stop and investigate")
        sched.step(score)
    w.model.load_state_dict(torch.load(path, map_location=device)['model_state_dict']); w.eval()
    return w

# --- adversarial_train_v3: from acc6(1), cell 14
def adversarial_train_v3(name, seed, epochs, lr, variant="cw", warmup=5,
                         train_eps=(2/255, 4/255, 8/255), val_eps=4/255, clip=1.0, use_cw=True, resume=False):
    set_seed(seed); w = build(name)
    w.model.load_state_dict(torch.load(f"{project_dir}/{name}_v2{TAG}_baseline_s{seed}.pth", map_location=device)['model_state_dict'])
    opt = torch.optim.Adam([p for p in w.parameters() if p.requires_grad], lr=lr)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    path = f"{project_dir}/{name}_v2{TAG}_defended_{variant}_s{seed}.pth"
    assert not os.path.exists(path), f"{path} exists, pick a new name"

    cnt = dfs["train"].Class.map(CMAP).value_counts().sort_index().values
    cw = torch.tensor(len(dfs["train"]) / (4 * cnt), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=cw if use_cw else None)
    print("class weights:", dict(zip(CLASSES, cw.cpu().numpy().round(2))) if use_cw else "off")

    gi = torch.randperm(len(sets["val"]), generator=torch.Generator().manual_seed(0))[:512].tolist()
    val_adv = DataLoader(Subset(sets["val"], gi), batch_size=32, shuffle=False)
    snap, loader = frozen_bn_state(w), make_train_loader(seed)
    ip = path.replace(".pth", "_INPROGRESS.pth"); start = 0
    if resume and os.path.exists(ip):
        ck = torch.load(ip, map_location=device, weights_only=False)
        if "opt" in ck:
            w.model.load_state_dict(ck["model_state_dict"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); start = ck["epoch"]; print("resuming from epoch", start)
    for ep in range(start, epochs):
        ramp = min(1.0, (ep + 1) / warmup)
        set_train(w); tl = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device); h = x.size(0) // 2
            eps = random.choice(train_eps) * ramp
            w.eval(); adv = margin_pgd_train(w, x[h:], y[h:], eps)
            set_train(w)
            xx, yy = torch.cat([x[:h], adv]), torch.cat([y[:h], y[h:]])
            opt.zero_grad(); loss = crit(w(xx), yy); loss.backward()
            nn.utils.clip_grad_norm_(w.parameters(), clip); opt.step()
            tl += loss.item() * yy.size(0); n += yy.size(0)
        if ep == 0: assert_frozen_bn(w, snap)
        acc, rec = eval_clean(w, val_loader_v2)
        w.eval(); P, T = [], []
        for xb, yb in val_adv:
            xb, yb = xb.to(device), yb.to(device)
            xa = margin_pgd_train(w, xb, yb, val_eps, steps=20)
            with torch.no_grad(): P.append(w(xa).argmax(1).cpu())
            T.append(yb.cpu())
        P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
        arec = np.array([(P[T == c] == c).mean() if (T == c).any() else np.nan for c in range(4)])
        print(f"ep {ep+1} ramp {ramp:.2f} loss {tl/n:.4f} clean val {acc:.4f} | {fmt(rec)} | adv val {(P == T).mean():.4f} | adv rec {fmt(arec)}")
        torch.save({'model_state_dict': w.model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),'epoch': ep + 1, 'seed': seed}, path.replace(".pth", "_INPROGRESS.pth"))
        if ep == epochs - 1:
            torch.save({'model_state_dict': w.model.state_dict(), 'seed': seed, 'epoch': ep + 1}, path)
        if ep == 3 and (P == T).mean() < 0.02:
            raise RuntimeError("GATE: adversarial val accuracy ~0 after epoch 2")
        sched.step(np.nanmean(rec) + np.nanmean(arec))
    w.model.load_state_dict(torch.load(path, map_location=device)['model_state_dict']); w.eval()
    return w

# --- val_report: from acc6(1), cell 14
def val_report(nm, m):
    for e in [2, 4]:
        rc, ra = per_class_robust(m, val_sub, e / 255)
        print(f"VAL {nm} eps={e}/255 | clean {fmt(rc)} (bal {np.mean(rc):.3f}) | robust {fmt(ra)} (bal {np.mean(ra):.3f})")

# --- derive: from acc7, cell 224
def derive(new_name, extra=()):
    src = inspect.getsource(adversarial_train_v3)
    for a, b in [("steps=20", "steps=VAL_STEPS"), ("< 0.02", "< GATE"),
                 ("def adversarial_train_v3(", f"def {new_name}("), *extra]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src, globals())

# --- trades_adv: from acc7, cell 224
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

# --- train_rand: from acc2, cell 254
def train_rand(model, seed=0):
    rand_guard()
    assert TAG == "_augf_rand", TAG
    out = f"{project_dir}/{model}_v2{TAG}_baseline_s{seed}.pth"
    assert not os.path.exists(out), f"exists, rename first: {out}"
    r = RECIPE[model]
    train_baseline(model, seed, r["epochs"], r["lr"])   # VERIFY argument order against the printed signature
    assert os.path.exists(out), f"expected checkpoint missing: {out}; ls project_dir for the actual name"

# --- per_class_robust: from acc6(1), cell 14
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
