"""06_gradcam_metrics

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
# source: acc3, cell 215
# ======================================================================
import os, torch, pandas as pd
from skimage.metrics import structural_similarity as ssim
from scipy.stats import spearmanr

OUT = f"{project_dir}/gradcam_metrics_v2_s2_cnn.csv"
assert not os.path.exists(OUT), OUT

def load_cnn(fn):
    w = build("cnn")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    return w.eval()
base = load_cnn("cnn_v2_augf_baseline_s2.pth")
defd = load_cnn("cnn_v2_augf_defended_s2.pth")

assert sum(m.training for m in base.modules()) == 0 and sum(m.training for m in defd.modules()) == 0

gc = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv")
gc = gc[gc["tier"] == "shared"]; assert len(gc) == 60
def gradcam(w, layer, x, y):
    acts = {}
    h = layer.register_forward_hook(lambda m, i, o: (acts.__setitem__("a", o), o.register_hook(lambda g: acts.__setitem__("g", g)))[1] and None)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def topk_iou(a, b, frac):
    k = int(frac * a.size)
    ia = set(np.argpartition(a.ravel(), -k)[-k:])
    ib = set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

def compute_gradcam_metrics(w, df_subset, dataset, eps, kind, model):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = w.model.features[12]
    results = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]
        x = x[None].to(device)
        yt = torch.tensor([int(y)], device=device)
        cam_c, pc = gradcam(w, layer, x, int(y))

        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cam_a, pa = gradcam(w, layer, xa, int(y))

        results.append(dict(
            model=model, kind=kind, eps=eps, test_idx=i, cls=r["class"], tier=r.tier, cluster=r.cluster,
            clean_pred=pc, adv_pred=pa,
            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
            iou10=topk_iou(cam_c, cam_a, 0.10),
            iou20=topk_iou(cam_c, cam_a, 0.20)
        ))
    return results
rows = []
for kind, m in [("base", base), ("def", defd)]:
    for eps in (2, 4, 8):
        rows += compute_gradcam_metrics(m, gc, sets["test"], eps=eps, kind=kind, model="cnn")
df = pd.DataFrame(rows); df["seed"] = 2
df.to_csv(OUT, index=False); print(len(df), "rows (expect 360)")

# ======================================================================
# source: acc4, cell 220
# ======================================================================
import os, torch, pandas as pd
from skimage.metrics import structural_similarity as ssim
from scipy.stats import spearmanr

OUT = f"{project_dir}/gradcam_metrics_v2_s2_resnet.csv"
assert not os.path.exists(OUT), OUT
assert [len(dfs[s]) for s in ("train","val","test")] == [8694, 1489, 1746]

def load_res(fn):
    w = build("resnet")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    return w.eval()

base = load_res("resnet_v2_augf_baseline_s2.pth")
defd = load_res("resnet_v2_augf_defended_plain_s2.pth")
assert sum(m.training for m in base.modules()) == 0 and sum(m.training for m in defd.modules()) == 0

gc = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv")
gc = gc[gc["tier"] == "shared"]; assert len(gc) == 60

def gradcam(w, layer, x, y):
    acts = {}
    h = layer.register_forward_hook(lambda m, i, o: (acts.__setitem__("a", o), o.register_hook(lambda g: acts.__setitem__("g", g)))[1] and None)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def topk_iou(a, b, frac):
    k = int(frac * a.size)
    ia = set(np.argpartition(a.ravel(), -k)[-k:])
    ib = set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

def compute_gradcam_metrics(w, df_subset, dataset, eps, kind, model):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = w.model.layer4[-1]
    results = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]
        x = x[None].to(device)
        yt = torch.tensor([int(y)], device=device)
        cam_c, pc = gradcam(w, layer, x, int(y))

        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cam_a, pa = gradcam(w, layer, xa, int(y))

        results.append(dict(
            model=model, kind=kind, eps=eps, test_idx=i, cls=r["class"], tier=r.tier, cluster=r.cluster,
            clean_pred=pc, adv_pred=pa,
            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
            iou10=topk_iou(cam_c, cam_a, 0.10),
            iou20=topk_iou(cam_c, cam_a, 0.20)
        ))
    return results

rows = []
for kind, m in [("base", base), ("def", defd)]:
    for eps in (2, 4, 8):
        rows += compute_gradcam_metrics(m, gc, sets["test"], eps=eps, kind=kind, model="resnet")

df = pd.DataFrame(rows); df["seed"] = 2
df.to_csv(OUT, index=False); print(len(df), "rows (expect 360)")
print(df.groupby(["kind","eps"])[["ssim","iou20"]].mean().round(3))

# ======================================================================
# source: acc4, cell 224
# ======================================================================
import os, torch, torch.nn.functional as F, numpy as np, pandas as pd

# ---- Grad-CAM++ (same interface and post-processing as your gradcam) ----
def gradcampp(w, layer, x, y):
    acts = {}
    def fh(m, i, o):
        acts["a"] = o
        o.register_hook(lambda g: acts.__setitem__("g", g))
    h = layer.register_forward_hook(fh)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    g2, g3 = g ** 2, g ** 3
    sa = a.sum((2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sa * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    wts = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    cam = F.relu((wts * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def get_layer(w, model):
    suffix = {"cnn": "features.12", "vgg": "features.28", "resnet": "layer4.2"}[model]
    ls = [m for n, m in w.named_modules() if n.endswith(suffix)]
    assert len(ls) == 1, (model, suffix, len(ls))
    return ls[0]

def metrics_both(w, df_subset, dataset, eps, kind, model, seed):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = get_layer(w, model)
    out = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]; x = x[None].to(device); y = int(y)
        yt = torch.tensor([y], device=device)
        torch.manual_seed(100000 + 100 * i + eps)                    # reproducible attack start
        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cams = {}
        for meth, fn in (("gradcam", gradcam), ("gradcampp", gradcampp_relu)):
            cam_c, pc = fn(w, layer, x, y)
            cam_a, pa = fn(w, layer, xa, y)
            cams[meth] = cam_c
            out.append(dict(seed=seed, method=meth, model=model, kind=kind, eps=eps, test_idx=i,
                            cls=r["class"], tier=r.tier, cluster=r.cluster, clean_pred=pc, adv_pred=pa,
                            collapsed_clean=bool(cam_c.std() == 0), collapsed_adv=bool(cam_a.std() == 0),
                            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
                            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
                            iou10=topk_iou(cam_c, cam_a, 0.10), iou20=topk_iou(cam_c, cam_a, 0.20)))
        agree = spearmanr(cams["gradcam"].ravel(), cams["gradcampp"].ravel())[0]   # clean-image agreement
        out[-1]["agree_clean"] = out[-2]["agree_clean"] = agree
    assert sum(m.training for m in w.modules()) == 0
    return out

CK = {"cnn":    ("cnn_v2_augf_baseline_s{s}.pth",    "cnn_v2_augf_defended_s{s}.pth"),
      "vgg":    ("vgg_v2_augf_baseline_s{s}.pth",    "vgg_v2_augf_defended_plain_lr3e5_s{s}.pth"),
      "resnet": ("resnet_v2_augf_baseline_s{s}.pth", "resnet_v2_augf_defended_plain_s{s}.pth")}

def run_one(model, seed):
    OUT = f"{project_dir}/gradcampp_metrics_v2_s{seed}_{model}.csv"
    assert not os.path.exists(OUT), OUT
    # must be the CLUSTER split
    assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]
    assert list(dfs["test"]["Class"].value_counts().reindex(["Normal", "Cyst", "Tumor", "Stone"])) == [624, 532, 300, 290]
    gc = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv"); gc = gc[gc["tier"] == "shared"]; assert len(gc) == 60
    rows = []
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        for eps in (2, 4, 8):
            rows += metrics_both(w, gc, sets["test"], eps, kind, model, seed)
        pd.DataFrame(rows).to_csv(OUT.replace(".csv", "_partial.csv"), index=False)
        del w; torch.cuda.empty_cache()
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print(len(df), "rows (expect 720 = 60 images x 3 eps x 2 kinds x 2 methods)")
    print(df.groupby(["method", "kind", "eps"])[["ssim", "iou20", "collapsed_adv"]].mean().round(3))
    print("clean agreement GradCAM vs GradCAM++ (Spearman):", df.drop_duplicates(["kind", "eps", "test_idx"]).agree_clean.mean().round(3))
    return df

run_one("vgg", 0)      # then ("vgg",1), ("vgg",2); split the nine jobs across accounts

# ======================================================================
# source: acc4, cell 228
# ======================================================================
import os, torch, torch.nn.functional as F, numpy as np, pandas as pd

# ---- Grad-CAM++ (same interface and post-processing as your gradcam) ----
def gradcampp(w, layer, x, y):
    acts = {}
    def fh(m, i, o):
        acts["a"] = o
        o.register_hook(lambda g: acts.__setitem__("g", g))
    h = layer.register_forward_hook(fh)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    g2, g3 = g ** 2, g ** 3
    sa = a.sum((2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sa * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    wts = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    cam = F.relu((wts * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def get_layer(w, model):
    suffix = {"cnn": "features.12", "vgg": "features.28", "resnet": "layer4.2"}[model]
    ls = [m for n, m in w.named_modules() if n.endswith(suffix)]
    assert len(ls) == 1, (model, suffix, len(ls))
    return ls[0]

def metrics_both(w, df_subset, dataset, eps, kind, model, seed):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = get_layer(w, model)
    out = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]; x = x[None].to(device); y = int(y)
        yt = torch.tensor([y], device=device)
        torch.manual_seed(100000 + 100 * i + eps)                    # reproducible attack start
        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cams = {}
        for meth, fn in (("gradcam", gradcam), ("gradcampp", gradcampp_relu)):
            cam_c, pc = fn(w, layer, x, y)
            cam_a, pa = fn(w, layer, xa, y)
            cams[meth] = cam_c
            out.append(dict(seed=seed, method=meth, model=model, kind=kind, eps=eps, test_idx=i,
                            cls=r["class"], tier=r.tier, cluster=r.cluster, clean_pred=pc, adv_pred=pa,
                            collapsed_clean=bool(cam_c.std() == 0), collapsed_adv=bool(cam_a.std() == 0),
                            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
                            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
                            iou10=topk_iou(cam_c, cam_a, 0.10), iou20=topk_iou(cam_c, cam_a, 0.20)))
        agree = spearmanr(cams["gradcam"].ravel(), cams["gradcampp"].ravel())[0]   # clean-image agreement
        out[-1]["agree_clean"] = out[-2]["agree_clean"] = agree
    assert sum(m.training for m in w.modules()) == 0
    return out

CK = {"cnn":    ("cnn_v2_augf_baseline_s{s}.pth",    "cnn_v2_augf_defended_s{s}.pth"),
      "vgg":    ("vgg_v2_augf_baseline_s{s}.pth",    "vgg_v2_augf_defended_plain_lr3e5_s{s}.pth"),
      "resnet": ("resnet_v2_augf_baseline_s{s}.pth", "resnet_v2_augf_defended_plain_s{s}.pth")}

def run_one(model, seed):
    OUT = f"{project_dir}/gradcampp_metrics_v2_s{seed}_{model}.csv"
    assert not os.path.exists(OUT), OUT
    # must be the CLUSTER split
    assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]
    assert list(dfs["test"]["Class"].value_counts().reindex(["Normal", "Cyst", "Tumor", "Stone"])) == [624, 532, 300, 290]
    gc = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv"); gc = gc[gc["tier"] == "shared"]; assert len(gc) == 60
    rows = []
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        for eps in (2, 4, 8):
            rows += metrics_both(w, gc, sets["test"], eps, kind, model, seed)
        pd.DataFrame(rows).to_csv(OUT.replace(".csv", "_partial.csv"), index=False)
        del w; torch.cuda.empty_cache()
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print(len(df), "rows (expect 720 = 60 images x 3 eps x 2 kinds x 2 methods)")
    print(df.groupby(["method", "kind", "eps"])[["ssim", "iou20", "collapsed_adv"]].mean().round(3))
    print("clean agreement GradCAM vs GradCAM++ (Spearman):", df.drop_duplicates(["kind", "eps", "test_idx"]).agree_clean.mean().round(3))
    return df

# ======================================================================
# source: acc5, cell 232
# ======================================================================
import gc
import os
import torch

# 1) Forcefully unbind any potential global objects referencing PyTorch models/tensors
for name in list(globals().keys()):
    try:
        val = globals()[name]
        # Aggressively delete any PyTorch modules, tensors, wrappers or dicts containing state dicts
        if isinstance(val, (torch.nn.Module, torch.Tensor)) or \
           (isinstance(val, dict) and 'model_state_dict' in val) or \
           'NormalizedModel' in str(type(val)) or \
           'CustomCNN' in str(type(val)) or \
           name in ['res_d0', 'res_b0', 'base', 'defd', 'w', 'vgg_b0', 'vgg_d0', \
                    'cnn_base_v2', 'cnn_def_v2', 'cnn_def_cw', 'cnn_ckpt', 'vgg_ckpt', 'resnet_ckpt', \
                    'MODELS', 'wrapped_models', 'models_dict', 'models_defended_dict', 'wrapped_defended_dict']:
            del globals()[name]
    except Exception:
        pass

# 2) Aggressive garbage collection loop to reclaim system and GPU memory
for _ in range(10):
    gc.collect()

if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"VRAM fully cleared. Current allocated: {torch.cuda.memory_allocated() / 1e6:.2f} MB")

# 3) Run evaluation with isolated model lifetimes
for s in (0, 1, 2):
    print(f"--- Running Evaluation for Seed {s} ---")
    target_file = f"{project_dir}/gradcampp_metrics_v2_s{s}_cnn.csv"
    if os.path.exists(target_file):
        print(f"Deleting existing file {target_file} to allow overwrite...")
        os.remove(target_file)

    # Run the evaluation for Custom CNN under seed s
    run_one("cnn", s)

    # Immediately clean up after seed run
    gc.collect()
    torch.cuda.empty_cache()

# ======================================================================
# source: acc6, cell 231
# ======================================================================
def load_res(fn):
    w = build("resnet")
    w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
    return w.eval()

base = load_res("resnet_v2_augf_baseline_s2.pth")
defd = load_res("resnet_v2_augf_defended_plain_s2.pth")
assert sum(m.training for m in base.modules()) == 0 and sum(m.training for m in defd.modules()) == 0

gc = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv")
gc = gc[gc["tier"] == "shared"]; assert len(gc) == 60

def gradcam(w, layer, x, y):
    acts = {}
    h = layer.register_forward_hook(lambda m, i, o: (acts.__setitem__("a", o), o.register_hook(lambda g: acts.__setitem__("g", g)))[1] and None)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def topk_iou(a, b, frac):
    k = int(frac * a.size)
    ia = set(np.argpartition(a.ravel(), -k)[-k:])
    ib = set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

def compute_gradcam_metrics(w, df_subset, dataset, eps, kind, model):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = w.model.layer4[-1]
    results = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]
        x = x[None].to(device)
        yt = torch.tensor([int(y)], device=device)
        cam_c, pc = gradcam(w, layer, x, int(y))

        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cam_a, pa = gradcam(w, layer, xa, int(y))

        results.append(dict(
            model=model, kind=kind, eps=eps, test_idx=i, cls=r["class"], tier=r.tier, cluster=r.cluster,
            clean_pred=pc, adv_pred=pa,
            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
            iou10=topk_iou(cam_c, cam_a, 0.10),
            iou20=topk_iou(cam_c, cam_a, 0.20)
        ))
    return results

# ======================================================================
# source: acc6, cell 235
# ======================================================================
import glob
print([os.path.basename(f) for f in glob.glob(f"{project_dir}/gradcampp_metrics_v2_*cnn*")])   # expect s0, s1; rename any s2 _partial first
run_one("cnn", 2)

# ======================================================================
# source: acc5(1), cell 13
# ======================================================================
BASE = "ct_kidney_data/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
CMAP = {"Normal": 0, "Cyst": 1, "Tumor": 2, "Stone": 3}
dfs = {s: pd.read_csv(f"{project_dir}/{s}_split_v2.csv").reset_index(drop=True) for s in ["train", "val", "test"]}

sets = {s: RawKidneyDataset(d, BASE, raw_tf) for s, d in dfs.items()}
sub_idx2 = torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")

sub_loader = DataLoader(Subset(sets["test"], sub_idx2), batch_size=32, shuffle=False)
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
def gradcam(w, layer, x, y):
    acts = {}
    h = layer.register_forward_hook(lambda m, i, o: (acts.__setitem__("a", o), o.register_hook(lambda g: acts.__setitem__("g", g)))[1] and None)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def topk_iou(a, b, frac):
    k = int(frac * a.size)
    ia = set(np.argpartition(a.ravel(), -k)[-k:])
    ib = set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

def compute_gradcam_metrics(w, df_subset, dataset, eps, kind, model):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = w.model.layer4[-1]
    results = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]
        x = x[None].to(device)
        yt = torch.tensor([int(y)], device=device)
        cam_c, pc = gradcam(w, layer, x, int(y))

        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cam_a, pa = gradcam(w, layer, xa, int(y))

        results.append(dict(
            model=model, kind=kind, eps=eps, test_idx=i, cls=r["class"], tier=r.tier, cluster=r.cluster,
            clean_pred=pc, adv_pred=pa,
            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
            iou10=topk_iou(cam_c, cam_a, 0.10),
            iou20=topk_iou(cam_c, cam_a, 0.20)
        ))
    return results
def gradcampp_relu(w, layer, x, y):
    acts = {}
    def fh(m, i, o):
        acts["a"] = o
        o.register_hook(lambda g: acts.__setitem__("g", g))
    h = layer.register_forward_hook(fh)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = F.relu(acts["a"].detach()), acts["g"]            # CHANGED: relu on activations
    g2, g3 = g ** 2, g ** 3
    sa = a.sum((2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sa * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    wts = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    cam = F.relu((wts * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

# ======================================================================
# source: acc5(1), cell 24
# ======================================================================
import os, torch, numpy as np, pandas as pd
import gc as pygc
from torch.utils.data import DataLoader, Subset

assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]      # cluster split
T = dfs["test"].reset_index(drop=True)
clus = T["group"].to_dict()
tum_idx = np.where(T["Class"] == "Tumor")[0].tolist()
print("Tumor test images:", len(tum_idx), "| clusters:", T.loc[tum_idx, "group"].nunique())   # expect 300 and 5

def round_robin(idx, n=20):
    by = {}
    for i in sorted(idx): by.setdefault(clus[i], []).append(i)
    out = []
    while len(out) < n and any(by.values()):
        for c in sorted(by):
            if by[c] and len(out) < n: out.append(by[c].pop(0))
    return out

def clean_correct_tumor(w):
    dl = DataLoader(Subset(sets["test"], tum_idx), batch_size=32, shuffle=False)
    P = []
    with torch.no_grad():
        for xb, yb in dl: P.append(w(xb.to(device)).argmax(1).cpu())
    P = torch.cat(P).numpy()
    return [i for i, p in zip(tum_idx, P) if p == CMAP["Tumor"]]

def run_tumor(model, seed):
    OUT = f"{project_dir}/tumor_tier_metrics_v2_s{seed}_{model}.csv"
    assert not os.path.exists(OUT), OUT
    rows, info = [], []
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        ok = clean_correct_tumor(w); sel = round_robin(ok, 20)
        info.append(dict(model=model, seed=seed, kind=kind, tumor_correct=len(ok), n_selected=len(sel),
                         n_clusters=len({clus[i] for i in sel}), sel_idx=sel)); print({k: v for k, v in info[-1].items() if k != "sel_idx"})
        if sel:
            sub = pd.DataFrame(dict(test_idx=sel, tier="tumor", cluster=[clus[i] for i in sel]))
            sub["class"] = "Tumor"
            for eps in (2, 4, 8):
                rows += metrics_both(w, sub, sets["test"], eps, kind, model, seed)
                pygc.collect(); torch.cuda.empty_cache()
                print(model, seed, kind, eps, "GPU GB:", round(torch.cuda.memory_allocated() / 1e9, 2))
        del w; torch.cuda.empty_cache()
    pd.DataFrame(info).to_csv(OUT.replace(".csv", "_info.csv"), index=False)
    if rows:
        df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
        print(df.groupby(["method", "kind", "eps"])[["ssim", "iou20", "collapsed_adv"]].mean().round(3))

for s in (0, 1, 2):          # one model per account or cell: cnn, vgg, resnet
    run_tumor("vgg", s)

# ======================================================================
# source: acc5(1), cell 25
# ======================================================================
import os, torch, numpy as np, pandas as pd
import gc as pygc
from torch.utils.data import DataLoader, Subset

assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]      # cluster split
T = dfs["test"].reset_index(drop=True)
clus = T["group"].to_dict()
tum_idx = np.where(T["Class"] == "Tumor")[0].tolist()
print("Tumor test images:", len(tum_idx), "| clusters:", T.loc[tum_idx, "group"].nunique())   # expect 300 and 5

def round_robin(idx, n=20):
    by = {}
    for i in sorted(idx): by.setdefault(clus[i], []).append(i)
    out = []
    while len(out) < n and any(by.values()):
        for c in sorted(by):
            if by[c] and len(out) < n: out.append(by[c].pop(0))
    return out

def clean_correct_tumor(w):
    dl = DataLoader(Subset(sets["test"], tum_idx), batch_size=32, shuffle=False)
    P = []
    with torch.no_grad():
        for xb, yb in dl: P.append(w(xb.to(device)).argmax(1).cpu())
    P = torch.cat(P).numpy()
    return [i for i, p in zip(tum_idx, P) if p == CMAP["Tumor"]]

def run_tumor(model, seed):
    OUT = f"{project_dir}/tumor_tier_metrics_v2_s{seed}_{model}.csv"
    assert not os.path.exists(OUT), OUT
    rows, info = [], []
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        ok = clean_correct_tumor(w); sel = round_robin(ok, 20)
        info.append(dict(model=model, seed=seed, kind=kind, tumor_correct=len(ok), n_selected=len(sel),
                         n_clusters=len({clus[i] for i in sel}), sel_idx=sel)); print({k: v for k, v in info[-1].items() if k != "sel_idx"})
        if sel:
            sub = pd.DataFrame(dict(test_idx=sel, tier="tumor", cluster=[clus[i] for i in sel]))
            sub["class"] = "Tumor"
            for eps in (2, 4, 8):
                rows += metrics_both(w, sub, sets["test"], eps, kind, model, seed)
                pygc.collect(); torch.cuda.empty_cache()
                print(model, seed, kind, eps, "GPU GB:", round(torch.cuda.memory_allocated() / 1e9, 2))
        del w; torch.cuda.empty_cache()
    pd.DataFrame(info).to_csv(OUT.replace(".csv", "_info.csv"), index=False)
    if rows:
        df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
        print(df.groupby(["method", "kind", "eps"])[["ssim", "iou20", "collapsed_adv"]].mean().round(3))

# ======================================================================
# source: acc5(1), cell 27
# ======================================================================
def tumor_ok(model, seed):
    out = {}
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        out[kind] = clean_correct_tumor(w); del w; torch.cuda.empty_cache()
    return out

def run_tumor2(model, seed):
    OUT = f"{project_dir}/tumor_tier_metrics_v2_s{seed}_{model}.csv"
    assert not os.path.exists(OUT), OUT
    ok = tumor_ok(model, seed)
    both = sorted(set(ok["base"]) & set(ok["def"])); paired = len(both) >= 10
    rows, info = [], []
    for kind, pat in zip(("base", "def"), CK[model]):
        sel = round_robin(both if paired else ok[kind], 20)
        info.append(dict(model=model, seed=seed, kind=kind, design="paired" if paired else "per_kind",
                         correct_base=len(ok["base"]), correct_def=len(ok["def"]), n_both=len(both),
                         n_selected=len(sel), n_clusters=len({clus[i] for i in sel}), sel_idx=sel))
        print({k: v for k, v in info[-1].items() if k != "sel_idx"})
        if not sel: continue
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{pat.format(s=seed)}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        sub = pd.DataFrame(dict(test_idx=sel, tier="tumor", cluster=[clus[i] for i in sel])); sub["class"] = "Tumor"
        for eps in (2, 4, 8):
            rows += metrics_both(w, sub, sets["test"], eps, kind, model, seed)
            pygc.collect(); torch.cuda.empty_cache()
            print(model, seed, kind, eps, "GPU GB:", round(torch.cuda.memory_allocated() / 1e9, 2))
        del w; torch.cuda.empty_cache()
    pd.DataFrame(info).to_csv(OUT.replace(".csv", "_info.csv"), index=False)
    if rows:
        df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
        print(df.groupby(["method", "kind", "eps"])[["ssim", "iou20", "collapsed_adv"]].mean().round(3))

for s in (0, 1, 2):
    run_tumor2("vgg", s)       # then in fresh sessions: "cnn" and "resnet"

# ======================================================================
# source: acc5(1), cell 29
# ======================================================================
import os, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import gc as pygc

QFILES = {0: ["gradcam_metrics_v2.csv"],
          1: ["gradcam_metrics_v2_s1.csv", "gradcam_metrics_v2_s1_vgg.csv"],
          2: ["gradcam_metrics_v2_s2_cnn.csv", "gradcam_metrics_v2_s2_resnet.csv", "gradcam_metrics_v2_s2_vgg.csv"]}
NAMES = {"cnn": "Custom CNN", "vgg": "VGG16", "resnet": "ResNet50"}
CLASSES = ["Normal", "Cyst", "Stone"]

def qual_selection(seed, eps=4):
    d = pd.concat([pd.read_csv(f"{project_dir}/{f}") for f in QFILES[seed]], ignore_index=True)
    d["model"] = d["model"].astype(str).str.lower().map(lambda s: "cnn" if ("cnn" in s or "custom" in s) else ("vgg" if "vgg" in s else "resnet"))
    d["cls_i"] = d["cls"].map(CMAP) if d["cls"].dtype == object else d["cls"]
    d = d[(d.eps == eps) & (d.tier == "shared")]
    assert not d.duplicated(["model", "kind", "test_idx"]).any()
    rows = []
    for m in ("cnn", "vgg", "resnet"):
        dm = d[d.model == m]
        b = dm[dm.kind == "base"].set_index("test_idx"); f = dm[dm.kind == "def"].set_index("test_idx")
        ok = [i for i in b.index.intersection(f.index)
              if b.loc[i, "clean_pred"] == b.loc[i, "cls_i"] and f.loc[i, "clean_pred"] == f.loc[i, "cls_i"] and pd.notna(f.loc[i, "spearman"])]
        for c in CLASSES:
            ids = [i for i in ok if f.loc[i, "cls_i"] == CMAP[c]]
            if not ids: print("no eligible image:", m, c); continue
            med = float(np.median([f.loc[i, "ssim"] for i in ids]))
            pick = min(ids, key=lambda i: (abs(f.loc[i, "ssim"] - med), i))
            rows.append(dict(model=m, cls=c, test_idx=int(pick), cluster=f.loc[pick, "cluster"],
                             def_ssim=round(f.loc[pick, "ssim"], 3), class_median=round(med, 3), n_eligible=len(ids)))
    sel = pd.DataFrame(rows)
    sel.to_csv(f"{project_dir}/fig4_selection_v3_s{seed}.csv", index=False); print(sel)
    return sel

def render_qual(seed, method="gradcam", eps=4):
    out = f"{project_dir}/fig4_qualitative_v3_s{seed}_{method}.png"
    assert not os.path.exists(out), out
    assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]
    sel = qual_selection(seed, eps)
    cam_fn = gradcam if method == "gradcam" else gradcampp_relu
    data = {}
    for m in ("cnn", "vgg", "resnet"):
        ws = {}
        for kind, pat in zip(("base", "def"), CK[m]):
            w = build(m); w.model.load_state_dict(torch.load(f"{project_dir}/{pat.format(s=seed)}", map_location=device)["model_state_dict"])
            for mod in w.modules():
                if isinstance(mod, torch.nn.ReLU): mod.inplace = False
            ws[kind] = w.eval()
        layer = {k: get_layer(v, m) for k, v in ws.items()}
        for _, r in sel[sel.model == m].iterrows():
            i = int(r.test_idx); x, y = sets["test"][i]; x = x[None].to(device); y = int(y)
            panel = {"img": x[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)}
            for kind in ("base", "def"):
                torch.manual_seed(100000 + 100 * i + eps)
                xa = margin_pgd_train(ws[kind], x, torch.tensor([y], device=device), eps / 255, steps=50).detach()
                cc, _ = cam_fn(ws[kind], layer[kind], x, y); ca, pa = cam_fn(ws[kind], layer[kind], xa, y)
                panel[kind] = (cc, ca, ssim(cc, ca, data_range=1.0, win_size=7), pa == y)
            data[(m, r.cls)] = panel
        del ws, layer; pygc.collect(); torch.cuda.empty_cache()

    rows = [(m, c) for m in ("cnn", "vgg", "resnet") for c in CLASSES if (m, c) in data]
    fig, ax = plt.subplots(len(rows), 5, figsize=(9, 1.85 * len(rows)))
    cols = ["CT slice", "Baseline,\nclean", f"Baseline,\nε = {eps}/255", "Defended,\nclean", f"Defended,\nε = {eps}/255"]
    for ri, (m, c) in enumerate(rows):
        p = data[(m, c)]
        ax[ri, 0].imshow(p["img"])
        for j, (kind, k) in enumerate((("base", 0), ("base", 1), ("def", 0), ("def", 1))):
            a = ax[ri, j + 1]; a.imshow(p["img"]); cam = p[kind][k]
            a.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            if k == 1:
                note = f"SSIM {p[kind][2]:.2f}" + ("" if p[kind][3] else ", misclassified") + (", collapsed" if cam.std() == 0 else "")
                a.set_xlabel(note, fontsize=7)
        for a in ax[ri]:
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
        ax[ri, 0].set_ylabel(f"{NAMES[m]}\n{c}", fontsize=8, rotation=0, ha="right", va="center", labelpad=10)
        if ri == 0:
            for j, t in enumerate(cols): ax[0, j].set_title(t, fontsize=8)
    plt.tight_layout(); plt.savefig(out, dpi=300, bbox_inches="tight"); plt.savefig(out.replace(".png", ".pdf"), bbox_inches="tight"); plt.show()
    print("Caption note: images chosen by a fixed rule at eps=4/255 (correctly classified by both models, non-constant defended map, "
          "defended SSIM closest to the class median); no manual selection. Maps are recomputed with a seeded attack, so the printed SSIM can differ slightly from the tables.")

render_qual(0, "gradcam")        # main figure; then (0, "gradcampp"), and seeds 1 and 2 as supplementary

# ======================================================================
# source: acc5(1), cell 53
# ======================================================================
import os, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import gc as pygc

QFILES = {0: ["gradcam_metrics_v2.csv"],
          1: ["gradcam_metrics_v2_s1.csv", "gradcam_metrics_v2_s1_vgg.csv"],
          2: ["gradcam_metrics_v2_s2_cnn.csv", "gradcam_metrics_v2_s2_resnet.csv", "gradcam_metrics_v2_s2_vgg.csv"]}
NAMES = {"cnn": "Custom CNN", "vgg": "VGG16", "resnet": "ResNet50"}
CLASSES = ["Normal", "Cyst", "Stone"]

def qual_selection(seed, eps=4):
    d = pd.concat([pd.read_csv(f"{project_dir}/{f}") for f in QFILES[seed]], ignore_index=True)
    d["model"] = d["model"].astype(str).str.lower().map(lambda s: "cnn" if ("cnn" in s or "custom" in s) else ("vgg" if "vgg" in s else "resnet"))
    d["cls_i"] = d["cls"].map(CMAP) if d["cls"].dtype == object else d["cls"]
    d = d[(d.eps == eps) & (d.tier == "shared")]
    assert not d.duplicated(["model", "kind", "test_idx"]).any()
    rows = []
    for m in ("cnn", "vgg", "resnet"):
        dm = d[d.model == m]
        b = dm[dm.kind == "base"].set_index("test_idx"); f = dm[dm.kind == "def"].set_index("test_idx")
        ok = [i for i in b.index.intersection(f.index)
              if b.loc[i, "clean_pred"] == b.loc[i, "cls_i"] and f.loc[i, "clean_pred"] == f.loc[i, "cls_i"] and pd.notna(f.loc[i, "spearman"])]
        for c in CLASSES:
            ids = [i for i in ok if f.loc[i, "cls_i"] == CMAP[c]]
            if not ids: print("no eligible image:", m, c); continue
            med = float(np.median([f.loc[i, "ssim"] for i in ids]))
            pick = min(ids, key=lambda i: (abs(f.loc[i, "ssim"] - med), i))
            rows.append(dict(model=m, cls=c, test_idx=int(pick), cluster=f.loc[pick, "cluster"],
                             def_ssim=round(f.loc[pick, "ssim"], 3), class_median=round(med, 3), n_eligible=len(ids)))
    sel = pd.DataFrame(rows)
    sel.to_csv(f"{project_dir}/fig4_selection_v3_s{seed}.csv", index=False); print(sel)
    return sel

def render_qual(seed, method="gradcam", eps=4):
    out = f"{project_dir}/fig4_qualitative_v3_s{seed}_{method}.png"
    assert not os.path.exists(out), out
    assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]
    sel = qual_selection(seed, eps)
    cam_fn = gradcam if method == "gradcam" else gradcampp_relu
    data = {}
    for m in ("cnn", "vgg", "resnet"):
        ws = {}
        for kind, pat in zip(("base", "def"), CK[m]):
            w = build(m);
            ckpt = torch.load(f"{project_dir}/{pat.format(s=seed)}", map_location="cuda")
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                w.model.load_state_dict(ckpt["model_state_dict"])
            else:
                w.model.load_state_dict(ckpt)
            for mod in w.modules():
                if isinstance(mod, torch.nn.ReLU): mod.inplace = False
            ws[kind] = w.eval()
        layer = {k: get_layer(v, m) for k, v in ws.items()}
        for _, r in sel[sel.model == m].iterrows():
            i = int(r.test_idx); x, y = sets["test"][i]; x = x[None].to(device); y = int(y)
            panel = {"img": x[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)}
            for kind in ("base", "def"):
                torch.manual_seed(100000 + 100 * i + eps)
                xa = margin_pgd_train(ws[kind], x, torch.tensor([y], device=device), eps / 255, steps=50).detach()
                cc, _ = cam_fn(ws[kind], layer[kind], x, y); ca, pa = cam_fn(ws[kind], layer[kind], xa, y)
                panel[kind] = (cc, ca, ssim(cc, ca, data_range=1.0, win_size=7), pa == y)
            data[(m, r.cls)] = panel
        del ws, layer; pygc.collect(); torch.cuda.empty_cache()

    rows = [(m, c) for m in ("cnn", "vgg", "resnet") for c in CLASSES if (m, c) in data]
    fig, ax = plt.subplots(len(rows), 5, figsize=(9, 1.85 * len(rows)))
    cols = ["CT slice", "Baseline,\nclean", f"Baseline,\nε = {eps}/255", "Defended,\nclean", f"Defended,\nε = {eps}/255"]
    for ri, (m, c) in enumerate(rows):
        p = data[(m, c)]
        ax[ri, 0].imshow(p["img"])
        for j, (kind, k) in enumerate((("base", 0), ("base", 1), ("def", 0), ("def", 1))):
            a = ax[ri, j + 1]; a.imshow(p["img"]); cam = p[kind][k]
            a.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            if k == 1:
                note = f"SSIM {p[kind][2]:.2f}" + ("" if p[kind][3] else ", misclassified") + (", collapsed" if cam.std() == 0 else "")
                a.set_xlabel(note, fontsize=7)
        for a in ax[ri]:
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
        ax[ri, 0].set_ylabel(f"{NAMES[m]}\n{c}", fontsize=8, rotation=0, ha="right", va="center", labelpad=10)
        if ri == 0:
            for j, t in enumerate(cols): ax[0, j].set_title(t, fontsize=8)
    plt.tight_layout(); plt.savefig(out, dpi=300, bbox_inches="tight"); plt.savefig(out.replace(".png", ".pdf"), bbox_inches="tight"); plt.show()
    print("Caption note: images chosen by a fixed rule at eps=4/255 (correctly classified by both models, non-constant defended map, "
          "defended SSIM closest to the class median); no manual selection. Maps are recomputed with a seeded attack, so the printed SSIM can differ slightly from the tables.")

# ======================================================================
# source: acc5(1), cell 54
# ======================================================================
from skimage.metrics import structural_similarity as ssim
from scipy.stats import spearmanr
render_qual(0, "gradcampp")      # then:
render_qual(1, "gradcam"); render_qual(1, "gradcampp")
render_qual(2, "gradcam"); render_qual(2, "gradcampp")

# ======================================================================
# source: acc6(1), cell 15
# ======================================================================
def gradcam(w, layer, x, y):
    acts = {}
    h = layer.register_forward_hook(lambda m, i, o: (acts.__setitem__("a", o), o.register_hook(lambda g: acts.__setitem__("g", g)))[1] and None)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def topk_iou(a, b, frac):
    k = int(frac * a.size)
    ia = set(np.argpartition(a.ravel(), -k)[-k:])
    ib = set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

def compute_gradcam_metrics(w, df_subset, dataset, eps, kind, model):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = w.model.layer4[-1]
    results = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]
        x = x[None].to(device)
        yt = torch.tensor([int(y)], device=device)
        cam_c, pc = gradcam(w, layer, x, int(y))

        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cam_a, pa = gradcam(w, layer, xa, int(y))

        results.append(dict(
            model=model, kind=kind, eps=eps, test_idx=i, cls=r["class"], tier=r.tier, cluster=r.cluster,
            clean_pred=pc, adv_pred=pa,
            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
            iou10=topk_iou(cam_c, cam_a, 0.10),
            iou20=topk_iou(cam_c, cam_a, 0.20)
        ))
    return results
def gradcampp_relu(w, layer, x, y):
    acts = {}
    def fh(m, i, o):
        acts["a"] = o
        o.register_hook(lambda g: acts.__setitem__("g", g))
    h = layer.register_forward_hook(fh)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = F.relu(acts["a"].detach()), acts["g"]            # CHANGED: relu on activations
    g2, g3 = g ** 2, g ** 3
    sa = a.sum((2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sa * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    wts = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    cam = F.relu((wts * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()
import os, torch, torch.nn.functional as F, numpy as np, pandas as pd

# ---- Grad-CAM++ (same interface and post-processing as your gradcam) ----
def gradcampp(w, layer, x, y):
    acts = {}
    def fh(m, i, o):
        acts["a"] = o
        o.register_hook(lambda g: acts.__setitem__("g", g))
    h = layer.register_forward_hook(fh)
    x = x.clone().requires_grad_(True)
    w.zero_grad(); logits = w(x); logits[0, y].backward(); h.remove()
    a, g = acts["a"].detach(), acts["g"]
    g2, g3 = g ** 2, g ** 3
    sa = a.sum((2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sa * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    wts = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    cam = F.relu((wts * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), logits.argmax(1).item()

def get_layer(w, model):
    suffix = {"cnn": "features.12", "vgg": "features.28", "resnet": "layer4.2"}[model]
    ls = [m for n, m in w.named_modules() if n.endswith(suffix)]
    assert len(ls) == 1, (model, suffix, len(ls))
    return ls[0]

def metrics_both(w, df_subset, dataset, eps, kind, model, seed):
    for m in w.modules():
        if isinstance(m, torch.nn.ReLU): m.inplace = False
    layer = get_layer(w, model)
    out = []
    for _, r in df_subset.iterrows():
        i = int(r.test_idx)
        x, y = dataset[i]; x = x[None].to(device); y = int(y)
        yt = torch.tensor([y], device=device)
        torch.manual_seed(100000 + 100 * i + eps)                    # reproducible attack start
        xa = margin_pgd_train(w, x, yt, eps / 255, steps=50).detach()
        cams = {}
        for meth, fn in (("gradcam", gradcam), ("gradcampp", gradcampp_relu)):
            cam_c, pc = fn(w, layer, x, y)
            cam_a, pa = fn(w, layer, xa, y)
            cams[meth] = cam_c
            out.append(dict(seed=seed, method=meth, model=model, kind=kind, eps=eps, test_idx=i,
                            cls=r["class"], tier=r.tier, cluster=r.cluster, clean_pred=pc, adv_pred=pa,
                            collapsed_clean=bool(cam_c.std() == 0), collapsed_adv=bool(cam_a.std() == 0),
                            ssim=ssim(cam_c, cam_a, data_range=1.0, win_size=7),
                            spearman=spearmanr(cam_c.ravel(), cam_a.ravel())[0],
                            iou10=topk_iou(cam_c, cam_a, 0.10), iou20=topk_iou(cam_c, cam_a, 0.20)))
        agree = spearmanr(cams["gradcam"].ravel(), cams["gradcampp"].ravel())[0]   # clean-image agreement
        out[-1]["agree_clean"] = out[-2]["agree_clean"] = agree
    assert sum(m.training for m in w.modules()) == 0
    return out

CK = {"cnn":    ("cnn_v2_augf_baseline_s{s}.pth",    "cnn_v2_augf_defended_s{s}.pth"),
      "vgg":    ("vgg_v2_augf_baseline_s{s}.pth",    "vgg_v2_augf_defended_plain_lr3e5_s{s}.pth"),
      "resnet": ("resnet_v2_augf_baseline_s{s}.pth", "resnet_v2_augf_defended_plain_s{s}.pth")}

def run_one(model, seed):
    OUT = f"{project_dir}/gradcampp_metrics_v2_s{seed}_{model}.csv"
    assert not os.path.exists(OUT), OUT
    # must be the CLUSTER split
    assert [len(dfs[s]) for s in ("train", "val", "test")] == [8694, 1489, 1746]
    assert list(dfs["test"]["Class"].value_counts().reindex(["Normal", "Cyst", "Tumor", "Stone"])) == [624, 532, 300, 290]
    gc = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv"); gc = gc[gc["tier"] == "shared"]; assert len(gc) == 60
    rows = []
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        for eps in (2, 4, 8):
            rows += metrics_both(w, gc, sets["test"], eps, kind, model, seed)
        pd.DataFrame(rows).to_csv(OUT.replace(".csv", "_partial.csv"), index=False)
        del w; torch.cuda.empty_cache()
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print(len(df), "rows (expect 720 = 60 images x 3 eps x 2 kinds x 2 methods)")
    print(df.groupby(["method", "kind", "eps"])[["ssim", "iou20", "collapsed_adv"]].mean().round(3))
    print("clean agreement GradCAM vs GradCAM++ (Spearman):", df.drop_duplicates(["kind", "eps", "test_idx"]).agree_clean.mean().round(3))
    return df

# ======================================================================
# source: acc6(1), cell 26
# ======================================================================
from scipy.stats import spearmanr
sub = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv")
sub = sub[sub["tier"] == "shared"].reset_index(drop=True)      # VERIFY tier label

w = build("vgg")
sd = torch.load(f"{project_dir}/vgg_v2_augf_baseline_s1.pth", map_location="cuda")
w.model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd)
w.eval() # Put the wrapper and all inner modules into eval mode

res = {}
for name, (inp, det) in {"a_inplaceOFF_cudnnDEFAULT": (True, False),
                         "c_BOTH":                    (True, True)}.items():
    set_cfg(inp, det)
    w.eval() # Ensure eval mode is maintained after setting configs
    out = metrics_both(w, sub, sets["test"], 4, "base", "vgg", 1)   # VERIFY argument order from v6 section 9
    df = pd.DataFrame(out) if not isinstance(out, pd.DataFrame) else out
    res[name] = df
    df.to_csv(f"{project_dir}/determinism_check_vgg_s1_{name}.csv", index=False)
    print(name, df.shape)

for name, df in res.items():
    keys = [c for c in ["method"] if c in df.columns]
    cm = df.groupby(keys + ["cluster"])[["ssim"]].mean().groupby(level=0 if keys else None).mean()
    print(name, "cluster-mean SSIM:\n", cm)
