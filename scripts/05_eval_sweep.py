"""05_eval_sweep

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
# source: acc1, cell 158
# ======================================================================
from torch.utils.data import Subset
def load_v2(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval(); return w
assert not torch.equal(sets["train_aug"][0][0], sets["train_aug"][0][0]), "augmentation is OFF, stop"

g = torch.Generator().manual_seed(0)
sub_idx2 = torch.randperm(len(sets["test"]), generator=g)[:500].tolist()
torch.save(sub_idx2, f"{project_dir}/strong_attack_subset_idx_v2.pt")
sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)

cnn_base_v2 = load_v2("cnn", "cnn_v2_augf_baseline_s0.pth")
cnn_def_v2  = load_v2("cnn", "cnn_v2_augf_defended_s0.pth")
run_sweep("CNN_v2_base_s0", cnn_base_v2)
run_sweep("CNN_v2_def_s0",  cnn_def_v2)

# ======================================================================
# source: acc1, cell 161
# ======================================================================
def load_v2(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval(); return w
cnn_def_cw = load_v2("cnn", "cnn_v2_augf_defended_cw_s0.pth")
run_sweep("CNN_v2_def_cw_s0", cnn_def_cw)

# ======================================================================
# source: acc1, cell 164
# ======================================================================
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
cnn_def_cw = load_v2("cnn", "cnn_v2_augf_defended_cw_s0.pth")
g = torch.Generator().manual_seed(0)

sub_idx2 = torch.randperm(len(sets["test"]), generator=g)[:500].tolist()

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)

cnn_def_v1 = load_v2("cnn", "cnn_v2_augf_defended_s0.pth")
for nm, m in [("first defense", cnn_def_v1), ("class-weighted", cnn_def_cw)]:
    for e in [2, 4]:
        rc, ra = per_class_robust(m, sub_loader, e / 255)
        print(f"{nm} eps={e}/255 | clean {fmt(rc)} (bal {np.mean(rc):.3f}) | robust {fmt(ra)} (bal {np.mean(ra):.3f})")

run_sweep("VGG_v2_base_s0", vgg_b0)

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
# source: acc1, cell 167
# ======================================================================
print("sub_loader uses new test set:", getattr(sub_loader.dataset, "dataset", None) is sets["test"])
vgg_b0 = load_v2("vgg", "vgg_v2_augf_baseline_s0.pth")
print("VGG clean on sub_loader:", eval_clean(vgg_b0, sub_loader)[0], "| on full v2 test:", eval_clean(vgg_b0, test_loader_v2)[0])

# rebuild the subset from the saved new-test indices, then rerun under a new name
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")
sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
print("VGG clean on rebuilt subset:", eval_clean(vgg_b0, sub_loader)[0])
run_sweep("VGG_v2_base_s0_fix", vgg_b0)

# ======================================================================
# source: acc1, cell 177
# ======================================================================
TAG = "_augf"
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]
run_sweep("VGG_v2_def_plain_lr3e5_s0", vgg_d0)

# ======================================================================
# source: acc1, cell 186
# ======================================================================
res_d0 = build("resnet")
res_d0.model.load_state_dict(torch.load(f"{project_dir}/resnet_v2_augf_defended_plain_s0.pth",
                             map_location=device, weights_only=False)["model_state_dict"])
res_d0.eval()
run_sweep("RES_v2_def_plain_s0", res_d0)

# ======================================================================
# source: acc1, cell 189
# ======================================================================
res_d0.eval()
for m in res_d0.modules():
    if isinstance(m, nn.BatchNorm2d): assert not m.training
print("subset clean:", acc_on(sub_loader, res_d0))   # must be 0.75
run_sweep("RES_v2_def_plain_s0_fix", res_d0)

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
# source: acc1, cell 194
# ======================================================================
import hashlib
def bn_hash(m):
    h = hashlib.md5()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            h.update(mod.running_mean.cpu().numpy().tobytes()); h.update(mod.running_var.cpu().numpy().tobytes())
    return h.hexdigest()

w = build("resnet")
w.model.load_state_dict(torch.load(f"{project_dir}/resnet_v2_augf_baseline_s0.pth", map_location=device, weights_only=False)["model_state_dict"])
w.eval()
print("BN in train mode:", sum(m.training for m in w.modules() if isinstance(m, nn.BatchNorm2d)))
print("subset clean:", acc_on(sub_loader, w))          # expect about 0.79
h0 = bn_hash(w)
run_sweep("RES_v2_base_s0_check", w)
print("BN unchanged after sweep:", bn_hash(w) == h0, "| BN in train mode:", sum(m.training for m in w.modules() if isinstance(m, nn.BatchNorm2d)))

# ======================================================================
# source: acc1, cell 196
# ======================================================================
TAG = "_augf"
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

res_b0 = build("resnet")
res_b0.model.load_state_dict(torch.load(f"{project_dir}/resnet_v2_augf_baseline_s0.pth",
                             map_location=device, weights_only=False)["model_state_dict"])
res_b0.eval()
run_sweep("RES_v2_base_s0_fix", res_b0)

# ======================================================================
# source: acc1, cell 197
# ======================================================================
res_d0 = build("resnet")
res_d0.model.load_state_dict(torch.load(f"{project_dir}/resnet_v2_augf_defended_plain_s0.pth",
                             map_location=device, weights_only=False)["model_state_dict"])
res_d0.eval()
run_sweep("RES_v2_def_plain_s0_fix2", res_d0)

# ======================================================================
# source: acc1, cell 198
# ======================================================================
import functools, torch, torch.nn as nn
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)

torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

for fn, nm, eps in [("resnet_v2_augf_defended_plain_s1.pth", "RES_v2_def_plain_s1", (0, 1, 2, 4, 8, 16, 32)),
                    ("resnet_v2_augf_baseline_s1.pth", "RES_v2_base_s1", (0, 1, 2, 4))]:
    w = build("resnet")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc1, cell 199
# ======================================================================
import functools, torch
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

w = build("resnet")
w.model.load_state_dict(torch.load(f"{project_dir}/resnet_v2_augf_baseline_s1.pth", map_location=device)["model_state_dict"])
w.eval(); assert sum(m.training for m in w.modules()) == 0
run_sweep("RES_v2_base_s1", w, eps_list=(0, 1, 2, 4))

# ======================================================================
# source: acc1, cell 202
# ======================================================================
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]
for fn, nm, eps in [("vgg_v2_augf_defended_plain_lr3e5_s1.pth", "VGG_v2_def_plain_lr3e5_s1", (0, 1, 2, 4, 8, 16, 32)),
                    ("vgg_v2_augf_baseline_s1.pth", "VGG_v2_base_s1", (0, 1, 2, 4))]:
    w = build("vgg")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc1, cell 203
# ======================================================================
for fn, nm, eps in [("vgg_v2_augf_defended_plain_lr3e5_s1.pth", "VGG_v2_def_plain_lr3e5_s1", (32)),
                    ("vgg_v2_augf_baseline_s1.pth", "VGG_v2_base_s1", (0, 1, 2, 4))]:
    w = build("vgg")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc1, cell 213
# ======================================================================
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]
for key, fn, nm, expect in [("vgg",    "vgg_v2_augf_baseline_s1.pth",    "VGG_v2_base_s1", 0.612),
                            ("resnet", "resnet_v2_augf_baseline_s1.pth", "RES_v2_base_s1", 0.820)]:
    w = build(key)
    ck = torch.load(f"{project_dir}/{fn}", map_location=device)
    w.model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w), "expected", expect)
    run_sweep(nm, w, eps_list=(8, 16, 32))

# ======================================================================
# source: acc1, cell 216
# ======================================================================
import os
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")
sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

for fn, nm, eps in [("vgg_v2_augf_baseline_s2.pth", "VGG_v2_base_s2", (0, 1, 2, 4, 8, 16, 32)),
                    ("vgg_v2_augf_defended_plain_lr3e5_s2.pth", "VGG_v2_def_plain_lr3e5_s2", (0, 1, 2, 4, 8, 16, 32))]:
    assert os.path.exists(f"{project_dir}/{fn}"), fn
    print(nm, "existing sweep csv:", os.path.exists(f"{project_dir}/strong_sweep_{nm}.csv"))  # expect False on first run
    w = build("vgg")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc1, cell 227
# ======================================================================
import copy, torch
from torch.utils.data import DataLoader, Subset
assert len(sub_loader.dataset) == 500
gi = torch.randperm(len(sets["val"]), generator=torch.Generator().manual_seed(0))[:512].tolist()
val512 = DataLoader(Subset(sets["val"], gi), batch_size=32, shuffle=False)
def clean_and_margin(w, loader, eps=4/255, steps=20):
    c = a = n = 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda(); w.eval()
        xa = margin_pgd_train(w, x, y, eps, steps=steps)
        with torch.no_grad(): c += (w(x).argmax(1) == y).sum().item(); a += (w(xa).argmax(1) == y).sum().item(); n += len(y)
    return round(c/n, 4), round(a/n, 4)
for s in [2]:                                   # then rerun with [1, 0] for comparison
    w = build("resnet"); sd = torch.load(f"{project_dir}/resnet_v2_augf_defended_plain_s{s}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval(); snap = copy.deepcopy(w.model.state_dict())
    for tag, ld in [("val512", val512), ("test500", sub_loader)]:
        for steps in (20, 50):
            print(f"s{s} {tag} margin-PGD-{steps} (clean, adv):", clean_and_margin(w, ld, steps=steps))
            w.model.load_state_dict(snap); w.eval()
        r = strong_eval(w, ld, 4/255); print(f"s{s} {tag} strong_eval:", {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
        w.model.load_state_dict(snap); w.eval()

# ======================================================================
# source: acc2, cell 209
# ======================================================================
TAG = "_augf"
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

for fn, nm in [("cnn_v2_augf_defended_s1.pth", "CNN_v2_def_plain_s1"), ("cnn_v2_augf_baseline_s1.pth", "CNN_v2_base_s1")]:
    w = build("cnn")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device, weights_only=False)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w)

# ======================================================================
# source: acc2, cell 221
# ======================================================================
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]
for fn, nm, eps in [("vgg_v2_augf_defended_plain_lr3e5_s1.pth", "VGG_v2_def_plain_lr3e5_s1", (32,)),
                    ("vgg_v2_augf_baseline_s1.pth", "VGG_v2_base_s1", (0, 1, 2, 4))]:
    w = build("vgg")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc2, cell 228
# ======================================================================
import os
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")
sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

for fn, nm, eps in [("vgg_v2_augf_baseline_s2.pth", "VGG_v2_base_s2", (16, 32)),
                    ("vgg_v2_augf_defended_plain_lr3e5_s2.pth", "VGG_v2_def_plain_lr3e5_s2", (0, 1, 2, 4, 8, 16, 32))]:
    assert os.path.exists(f"{project_dir}/{fn}"), fn
    print(nm, "existing sweep csv:", os.path.exists(f"{project_dir}/strong_sweep_{nm}.csv"))  # expect False on first run
    w = build("vgg")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc2, cell 269
# ======================================================================
def load_w(m, f):
    w = build(m); sd = torch.load(f"{project_dir}/{f}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval(); return w
run_sweep("VGG_common_def_pgd_s0", load_w("vgg", "vgg_v2_common_lr1e4_defended_pgd_s0"), eps_list=(4, 8))

# ======================================================================
# source: acc3, cell 214
# ======================================================================
import os
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")
sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

for fn, nm, eps in [("cnn_v2_augf_baseline_s2.pth", "CNN_v2_base_s2", (0, 1, 2, 4, 8, 16, 32)),
                    ("cnn_v2_augf_defended_s2.pth", "CNN_v2_def_plain_s2", (0, 1, 2, 4, 8, 16, 32))]:
    assert os.path.exists(f"{project_dir}/{fn}"), fn
    print(nm, "existing sweep csv:", os.path.exists(f"{project_dir}/strong_sweep_{nm}.csv"))  # expect False on first run
    w = build("cnn")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=eps)

# ======================================================================
# source: acc3, cell 219
# ======================================================================
import os
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")
sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
assert getattr(sub_loader.dataset, "dataset", None) is sets["test"]

for fn, nm in [("resnet_v2_augf_baseline_s2.pth", "RES_v2_base_s2"),
               ("resnet_v2_augf_defended_plain_s2.pth", "RES_v2_def_plain_s2")]:
    assert os.path.exists(f"{project_dir}/{fn}"), fn
    print(nm, "existing sweep csv:", os.path.exists(f"{project_dir}/strong_sweep_{nm}.csv"))   # expect False
    w = build("resnet")   # VERIFY: builder name unverified in the handoff
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    w.eval(); assert sum(m.training for m in w.modules()) == 0
    print(nm, "subset clean:", acc_on(sub_loader, w))
    run_sweep(nm, w, eps_list=(0, 1, 2, 4, 8, 16, 32))

# ======================================================================
# source: acc7, cell 225
# ======================================================================
MODEL ="vgg"
def load_w(m, f):
    w = build(m); sd = torch.load(f"{project_dir}/{f}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval(); return w
test_loader = DataLoader(sets["test"], batch_size=64, shuffle=False, num_workers=2)
assert len(sub_loader.dataset) == 500
for kind in ["baseline", "defended_pgd", "defended_trades"]:
    w = load_w(MODEL, f"{MODEL}_v2_common_lr1e4_{kind}_s0"); acc, rec = eval_clean(w, test_loader)
    print(kind, "TEST acc", round(float(acc), 4), "recall", np.round(rec, 3))
for kind, tag in [("defended_pgd", "pgd"), ("defended_trades", "trades")]:
    run_sweep(f"VGG_common_def_{tag}_s0", load_w(MODEL, f"{MODEL}_v2_common_lr1e4_{kind}_s0"))

# ======================================================================
# source: acc7, cell 226
# ======================================================================
run_sweep("VGG_common_def_pgd_s0", load_w("vgg", "vgg_v2_common_lr1e4_defended_pgd_s0"), eps_list=(4, 8))
run_sweep("RES_common_def_trades_s0", load_w("resnet", "resnet_v2_common_lr1e4_defended_trades_s0"), eps_list=(4, 2, 1, 8))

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
# source: acc5(1), cell 60
# ======================================================================
MODEL = "resnet"
def load_w(m, f):
    w = build(m); sd = torch.load(f"{project_dir}/{f}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval(); return w
test_loader = DataLoader(sets["test"], batch_size=64, shuffle=False, num_workers=2)
assert len(sub_loader.dataset) == 500
for kind in ["baseline", "defended_pgd", "defended_trades"]:
    w = load_w(MODEL, f"{MODEL}_v2_common_lr1e4_{kind}_s0"); acc, rec = eval_clean(w, test_loader)
    print(kind, "TEST acc", round(float(acc), 4), "recall", np.round(rec, 3))
for kind, tag in [("defended_pgd", "pgd"), ("defended_trades", "trades")]:
    run_sweep(f"RES_common_def_{tag}_s0", load_w(MODEL, f"{MODEL}_v2_common_lr1e4_{kind}_s0"))

# ======================================================================
# source: acc6(1), cell 43
# ======================================================================
# Run the robust sweep for cnn seed 0 to generate the missing data
print("Running sweep for Custom CNN under seed 0...")

# Ensure custom_cnn is loaded and wrapped properly
cnn_seed0_wrapped = build("cnn")

# Load seed 0 checkpoint
ckpt_s0_path = f"{project_dir}/cnn_v2_augf_defended_s0.pth"
if not os.path.exists(ckpt_s0_path):
    # Try alternative naming pattern if needed
    ckpt_s0_path = f"{project_dir}/custom_cnn_baseline.pth"

print(f"Loading checkpoint: {ckpt_s0_path}")
ckpt = torch.load(ckpt_s0_path, map_location=device)
cnn_seed0_wrapped.model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
cnn_seed0_wrapped.eval()

# Run sweep for cnn
cnn_s0_df = run_sweep("cnn", cnn_seed0_wrapped, eps_list=(0, 1, 2, 4, 8, 16, 32))
display(cnn_s0_df)

# ======================================================================
# source: acc6(1), cell 49
# ======================================================================
import torch
import numpy as np
import pandas as pd

# Safely load the TRADES-defended VGG16 model (seed 0)
model_name = "vgg"
ckpt_name = "vgg_v2_common_lr1e4_defended_trades_s0"
print(f"Loading {ckpt_name}...")

trades_model = build(model_name)
sd = torch.load(f"{project_dir}/{ckpt_name}.pth", map_location="cuda", weights_only=False)
trades_model.model.load_state_dict(sd["model_state_dict"])
trades_model.eval()

# Run the standard robustness sweep
sweep_results = run_sweep("VGG_common_def_trades_s0", trades_model)
display(sweep_results)

# ======================================================================
# source: acc6(1), cell 50
# ======================================================================
def load_w(m, f):
    w = build(m); sd = torch.load(f"{project_dir}/{f}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval(); return w
run_sweep("VGG_common_def_pgd_s0", load_w("vgg", "vgg_v2_common_lr1e4_defended_pgd_s0"), eps_list=(16,32))
