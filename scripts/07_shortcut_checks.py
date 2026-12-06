"""07_shortcut_checks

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
# source: acc2, cell 246
# ======================================================================
import numpy as np, pandas as pd, torch, os
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
CL = {0: "Normal", 1: "Cyst", 2: "Tumor", 3: "Stone"}
from skimage.filters import gaussian
from skimage.morphology import binary_opening, disk
from skimage.measure import label
from scipy.ndimage import binary_fill_holes
def body_mask(img, thr=0.04):
    m = gaussian(img, 1.0) > thr
    m = binary_opening(m, disk(2))
    lab = label(m)
    if lab.max() == 0: return m
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return binary_fill_holes(m)
def eval_ckpt2(model, fname, tag_out):
    # VERIFY: build(model) returns a wrapper with .model; the ckpt is a plain state_dict
    assert len(sets["test"]) == 1746
    y = dfs["test"]["class"].map(CMAP).values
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
            P.append(w(x.cuda()).argmax(1).cpu().numpy())                 # VERIFY: w(x) vs w.model(x), as in 2a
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

# ======================================================================
# source: acc5(1), cell 31
# ======================================================================
import warnings; warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

THR = 0.04
def body_mask(g):
    m = binary_opening(gaussian(g, 1.0) > THR, disk(2))
    lab, n = ndi.label(m)
    if n == 0: return np.zeros_like(m)
    m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return ndi.binary_fill_holes(m)
M = np.stack([body_mask(g) for g in G])
print("mean mask area fraction:", M.mean().round(3), "| empty:", int((M.sum((1, 2)) == 0).sum()))

D = np.array([desc(m) for m in M])
full["aspect"] = D[:, 0]
full["orient"] = np.where(full["aspect"] < 1.0, "coronal?", "axial?")            # fixed rule, not tuned
full["level"] = [g[m].mean() if m.any() else np.nan for g, m in zip(G, M)]       # mean intensity inside the body
full["level_q"] = pd.qcut(full["level"], 3, labels=["dark", "mid", "bright"])
print(pd.crosstab([full.split, full.orient], full.Class)); print(pd.crosstab([full.split, full.level_q], full.Class))

rng = np.random.default_rng(0)
fig, ax = plt.subplots(3, 12, figsize=(18, 5))
for r, (col, val) in enumerate((("orient", "coronal?"), ("orient", "axial?"), ("level_q", "dark"))):
    ids = rng.choice(np.where(full[col] == val)[0], 12, replace=False)
    for k, i in enumerate(ids):
        ax[r, k].imshow(G[i], cmap="gray"); ax[r, k].contour(M[i], levels=[0.5], colors="r", linewidths=0.6)
        ax[r, k].axis("off"); ax[r, k].set_title(f"{full.Class[i]}", fontsize=7)
    ax[r, 0].text(-0.1, 0.5, f"{val}", transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right")
plt.tight_layout(); plt.savefig(f"{project_dir}/shortcut_orientation_grid_v2.png", dpi=200); plt.show()

# ======================================================================
# source: acc5(1), cell 41
# ======================================================================
import numpy as np, pandas as pd
from skimage.filters import gaussian
from skimage.morphology import binary_opening, disk
from skimage.measure import label
from scipy.ndimage import binary_fill_holes
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

imgs = np.load(f"{project_dir}/shortcut_imgs128_v1.npy")
print(imgs.shape, imgs.min(), imgs.max())     # if max > 1.5: imgs = imgs / 255.0

def body_mask(img, thr=0.04):
    m = gaussian(img, 1.0) > thr
    m = binary_opening(m, disk(2))
    lab = label(m)
    if lab.max() == 0: return m
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return binary_fill_holes(m)

ns = [len(dfs[s]) for s in ("train", "val", "test")]
assert len(imgs) == sum(ns)
sl = {"train": slice(0, ns[0]), "val": slice(ns[0], ns[0]+ns[1]), "test": slice(ns[0]+ns[1], None)}
y = {s: dfs[s]["Class"].map(CMAP).values for s in sl}
grp = dfs["test"]["group"].values
masks = np.stack([body_mask(i) for i in imgs])

def f_mean(I, M):
    return np.array([[i[m].mean() if m.any() else 0.0] for i, m in zip(I, M)])
def f_hist(I, M, b=16):
    return np.array([np.histogram(i[m], bins=b, range=(0, 1))[0] / max(m.sum(), 1) if m.any() else np.zeros(b) for i, m in zip(I, M)])

def boot_ci(yt, yp, g, B=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}; out = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        out.append(balanced_accuracy_score(yt[ii], yp[ii]))
    return np.percentile(out, [2.5, 97.5])

rows = []
for name, fn in [("brightness_mean", f_mean), ("brightness_hist16", f_hist)]:
    Xtr, Xte = fn(imgs[sl["train"]], masks[sl["train"]]), fn(imgs[sl["test"]], masks[sl["test"]])
    rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1).fit(Xtr, y["train"])
    p = rf.predict(Xte)
    lo, hi = boot_ci(y["test"], p, grp)
    rows.append(dict(feature=name, bal_acc=balanced_accuracy_score(y["test"], p), lo=lo, hi=hi, chance=0.25))
    print(name); print(pd.crosstab(y["test"], p))     # rows = true N/C/T/S, cols = predicted
res = pd.DataFrame(rows); print(res)
res.to_csv(f"{project_dir}/shortcut_classifiers_v2.csv", index=False)

# ======================================================================
# source: acc5(1), cell 44
# ======================================================================
from skimage.morphology import convex_hull_image
off = ns[0] + ns[1]
hull_test = np.stack([convex_hull_image(m) if m.any() else m for m in masks[off:]])
print(hull_test.shape, hull_test.mean())             # (1746, 128, 128)
np.save(f"{project_dir}/shortcut_hull128_test_v1.npy", hull_test)

# ======================================================================
# source: acc5(1), cell 47
# ======================================================================
m2 = np.stack([body_mask(i, thr=0.02) for i in imgs[off:]])
h2 = np.stack([convex_hull_image(m) if m.any() else m for m in m2])
ratio = hull_test.sum((1, 2)) / np.maximum(h2.sum((1, 2)), 1)
flag = ratio < 0.9
print(flag.sum(), "of 1746 flagged")
R = pd.read_csv(f"{project_dir}/shortcut_2c_vgg_v1.csv"); R["flag"] = flag[R.test_idx.values]
print(R.flag.groupby([R.kind, R.seed]).sum())
print(R[~R.flag].groupby(["kind", "seed"]).agg(n=("enrich", "size"), clusters=("cluster", "nunique"),
      mass_out=("mass_out", "mean"), enrich=("enrich", "mean")).round(3))

# ======================================================================
# source: acc5(1), cell 51
# ======================================================================
from skimage.measure import regionprops
def f_sil(I, M):        # body silhouette only, 32x32 block mean of the mask
    return np.array([m.reshape(32, 4, 32, 4).mean((1, 3)).ravel() for m in M])
def f_corner(I, M, k=16):  # four 16x16 corner patches, 4 intensity stats each
    r = []
    for i in I:
        c = [i[:k, :k], i[:k, -k:], i[-k:, :k], i[-k:, -k:]]
        r.append(np.concatenate([[p.mean(), p.std(), p.max(), np.median(p)] for p in c]))
    return np.array(r)
def f_shape(I, M):      # area share, bbox aspect, centroid, solidity, eccentricity
    r = []
    for m in M:
        if not m.any(): r.append(np.zeros(6)); continue
        p = regionprops(m.astype(int))[0]; h = p.bbox[2] - p.bbox[0]; w_ = p.bbox[3] - p.bbox[1]
        r.append([m.mean(), w_ / h, p.centroid[0] / 128, p.centroid[1] / 128, p.solidity, p.eccentricity])
    return np.array(r)

# Re-establish the y split dictionary to prevent global variable overwrite conflicts
y_split = {s: dfs[s]["Class"].map(CMAP).values for s in sl}

rows = []
for name, fn in [("silhouette32", f_sil), ("corners", f_corner), ("shape6", f_shape)]:
    Xtr, Xte = fn(imgs[sl["train"]], masks[sl["train"]]), fn(imgs[sl["test"]], masks[sl["test"]])
    ytr, yte = y_split["train"], y_split["test"]

    rf = RandomForestClassifier(
        300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1
    ).fit(Xtr, ytr)
    p = rf.predict(Xte); lo, hi = boot_ci(y_split["test"], p, grp)
    rows.append(dict(feature=name, bal_acc=balanced_accuracy_score(y_split["test"], p), lo=lo, hi=hi, chance=0.25))
    print(name); print(pd.crosstab(y_split["test"], p))
res = pd.DataFrame(rows); print(res)
res.to_csv(f"{project_dir}/shortcut_classifiers_v3_fixedmask.csv", index=False)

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
# source: acc6(1), cell 31
# ======================================================================
b2 = pd.read_csv(f"{P}/shortcut_classifiers_v2.csv"); b3 = pd.read_csv(f"{P}/shortcut_classifiers_v3_fixedmask.csv")
print(list(b2.columns), list(b3.columns))
# VERIFY columns: name, bal_acc, ci_lo, ci_hi
b = pd.concat([b2, b3], ignore_index=True)
nm, v, lo, hi = [next(c for c in b.columns if c.lower() in opts) for opts in
                 [("name","feature","classifier","features"), ("bal_acc","balanced_accuracy","bacc"), ("ci_lo","lo","ci_low"), ("ci_hi","hi","ci_high")]]
fig, ax = plt.subplots(figsize=(6, 3.2))
y = np.arange(len(b)); ax.errorbar(b[v], y, xerr=[b[v]-b[lo], b[hi]-b[v]], fmt="o", capsize=3)
ax.axvline(0.25, ls="--", color="gray"); ax.set_yticks(y); ax.set_yticklabels(b[nm]); ax.set_xlabel("Balanced accuracy (chance 0.25)")
plt.tight_layout(); plt.savefig(f"{P}/fig_shortcut_classifiers_v2.png", dpi=300); plt.show()

e = pd.read_csv(f"{P}/shortcut_2c_stats_v1.csv"); print(e.to_string())   # enrichment table; paste if you want it plotted

# ======================================================================
# source: acc6(1), cell 38
# ======================================================================
P=project_dir; b2 = pd.read_csv(f"{P}/shortcut_classifiers_v2.csv"); b3 = pd.read_csv(f"{P}/shortcut_classifiers_v3_fixedmask.csv")
pb2 = pd.read_csv(f"{P}/shortcut_classifiers_v2.csv"); b3 = pd.read_csv(f"{P}/shortcut_classifiers_v3_fixedmask.csv")
b = pd.concat([b2, b3], ignore_index=True)
tb = pd.DataFrame({"Feature set": b["feature"], "Balanced acc (95% cluster CI)": b.apply(lambda r: f"{r.bal_acc:.3f} ({r.lo:.3f}-{r.hi:.3f})", axis=1),
                   "CI excludes chance 0.25": (b["lo"] > 0.25).map({True: "yes", False: "no"})})
save(tb, "table5_shortcut_classifiers")

e = pd.read_csv(f"{P}/shortcut_2c_stats_v1.csv"); e["model"] = e["model"].map(LAB)
save(e, "table6_gradcam_enrichment_outside_hull")   # 1 = uniform; base/defd = mean of cluster means

fig, axs = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axs[0]; y = np.arange(len(b))[::-1]
ax.errorbar(b["bal_acc"], y, xerr=[b["bal_acc"] - b["lo"], b["hi"] - b["bal_acc"]], fmt="o", capsize=3)
ax.axvline(0.25, ls="--", color="gray"); ax.set_yticks(y); ax.set_yticklabels(b["feature"]); ax.set_xlabel("Balanced accuracy (chance 0.25)")
ax = axs[1]
ee = pd.read_csv(f"{P}/shortcut_2c_stats_v1.csv")
for mi, mo in enumerate(MODELS):
    for sd in [0, 1, 2]:
        r = ee[(ee["model"] == mo) & (ee["seed"] == sd)]
        if r.empty: continue
        x = mi + (sd - 1) * 0.2; ax.plot([x, x], [r["base"].iloc[0], r["defd"].iloc[0]], color="gray", lw=1)
        ax.plot(x, r["base"].iloc[0], "o", color="tab:blue", label="Baseline" if (mi == 0 and sd == 0) else None)
        ax.plot(x, r["defd"].iloc[0], "s", color="tab:red", label="Defended" if (mi == 0 and sd == 0) else None)
ax.axhline(1, ls="--", color="gray"); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[m] for m in MODELS])
ax.set_ylabel("Grad-CAM mass outside body / area share"); ax.legend(frameon=False)
savefig("fig_shortcut_classifiers_and_enrichment")
