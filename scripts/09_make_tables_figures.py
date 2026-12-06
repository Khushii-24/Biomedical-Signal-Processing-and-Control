"""09_make_tables_figures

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
# source: acc1, cell 20
# ======================================================================
import glob, pandas as pd
P = project_dir
fs = [f for f in sorted(glob.glob(f"{P}/tumor_tier_metrics_v2_s*_*.csv")) if "_info" not in f and "_v1" not in f]
print(len(fs))  # must be 9
T = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
tt = T.groupby(["model","seed","method","kind","eps"]).agg(n_img=("test_idx","nunique"), n_clusters=("cluster","nunique"),
      ssim=("ssim","mean"), collapse_adv=("collapsed_adv","mean")).round(3).reset_index()
tt.to_csv(f"{P}/final_package/table7_tumor_tier_descriptive.csv", index=False)
print(tt.to_string())

# ======================================================================
# source: acc1, cell 21
# ======================================================================
print(pd.read_csv(f"{project_dir}/final_package/table2_defended_sweep_worstcase.csv").query("model.str.contains('cnn|CNN')").to_string())

# ======================================================================
# source: acc1, cell 22
# ======================================================================
import matplotlib.pyplot as plt, numpy as np
m = ["Custom CNN","VGG16","ResNet50"]; cl = [0.785,0.625,0.797]; rd = [1,1,1]
fig, ax = plt.subplots(1,2, figsize=(8,3.2))
x = np.arange(3); ax[0].bar(x-0.18, cl, 0.36, label="Cluster-disjoint"); ax[0].bar(x+0.18, rd, 0.36, label="Random")
ax[0].set_xticks(x); ax[0].set_xticklabels(m); ax[0].set_ylim(0,1.05); ax[0].set_ylabel("Test accuracy"); ax[0].legend(frameon=False); ax[0].set_title("(a)")
ax[1].bar(["Cluster-disjoint","Random"], [0, 0.9949], color=["C0","C1"]); ax[1].set_ylim(0,1.05)
ax[1].set_ylabel("Test clusters also in training"); ax[1].set_title("(b)")
plt.tight_layout(); plt.savefig(f"{P}/final_package/fig1_leakage_overview.pdf"); plt.savefig(f"{P}/final_package/fig1_leakage_overview.png", dpi=300)

# ======================================================================
# source: acc1, cell 204
# ======================================================================
import numpy as np, pandas as pd
P = project_dir
# full-test numbers from the handoff plus VGG16 seed 1 (acc, ci_lo, ci_hi, recall N/C/T/S)
A = [
 ("Custom CNN",0,"base",.785,.659,.874,(.793,.927,.467,.834)), ("Custom CNN",0,"def",.724,.553,.862,(.870,1.000,.337,.303)),
 ("Custom CNN",1,"base",.677,.509,.823,(.822,.861,.150,.572)), ("Custom CNN",1,"def",.667,.479,.820,(.803,.979,.120,.369)),
 ("VGG16",0,"base",.625,.474,.762,(.731,.756,.077,.724)),     ("VGG16",0,"def",.591,.408,.749,(.777,.868,.043,.248)),
 ("VGG16",1,"base",.631,.489,.759,(.622,.844,.100,.810)),     ("VGG16",1,"def",.658,.502,.802,(.657,.861,.140,.824)),
 ("ResNet50",0,"base",.797,.639,.923,(.893,.910,.297,.903)),  ("ResNet50",0,"def",.767,.602,.897,(.978,.865,.437,.476)),
 ("ResNet50",1,"base",.835,.685,.951,(.897,.992,.290,.976)),  ("ResNet50",1,"def",.841,.701,.951,(.904,.962,.370,.972)),
]
T1 = pd.DataFrame([dict(model=m, seed=s, kind=k, acc=a, ci_lo=lo, ci_hi=hi,
        rec_normal=r[0], rec_cyst=r[1], rec_tumor=r[2], rec_stone=r[3]) for m,s,k,a,lo,hi,r in A])
T1["acc_ci"] = T1.apply(lambda r: f"{r.acc:.3f} ({r.ci_lo:.3f}-{r.ci_hi:.3f})", axis=1)
T1.to_csv(f"{P}/table_accuracy_recall_v2.csv", index=False)
print(T1[["model","seed","kind","acc_ci","rec_normal","rec_cyst","rec_tumor","rec_stone"]].to_string(index=False))

# Table II: worst-case accuracy (%) on the 500-image test subset
S = pd.read_csv(f"{P}/sweep_master_v2.csv")
nm = {"cnn":"Custom CNN","vgg":"VGG16","resnet":"ResNet50"}
def g(m,k,s,e):
    r = S[(S.model==m)&(S.kind==k)&(S.seed==s)&(S.eps==e)].worst
    return 100*r.iloc[0] if len(r) else np.nan
def both(m,k,e): return " / ".join("n/a" if np.isnan(v) else f"{v:.1f}" for v in (g(m,k,0,e), g(m,k,1,e)))
rows = []
for m in ["cnn","vgg","resnet"]:
    bmax = [S[(S.model==m)&(S.kind=="base")&(S.seed==s)&(S.eps>=1)].worst.max()*100 for s in (0,1)]
    rows.append({"Model": nm[m], "Clean base": both(m,"base",0), "Clean def": both(m,"def",0),
                 "Def 1/255": both(m,"def",1), "Def 2/255": both(m,"def",2), "Def 4/255": both(m,"def",4),
                 "Def 8/255": both(m,"def",8), "Def 16/255": both(m,"def",16),
                 "Base max over eps>=1": " / ".join(f"{b:.1f}" for b in bmax)})
T2 = pd.DataFrame(rows); T2.to_csv(f"{P}/table2_adv_acc_v2.csv", index=False); print(T2.to_string(index=False))

# ======================================================================
# source: acc1, cell 205
# ======================================================================
rng = np.random.default_rng(0)
def boot_ci(x, n=10000):
    x = np.asarray(x); m = rng.choice(x, (n, len(x))).mean(1); return np.percentile(m, [2.5, 97.5])
def signflip_p(x):
    x = np.asarray(x); obs = abs(x.mean())
    s = rng.choice([1,-1], (200000, len(x)))
    return ((np.abs((s*x).mean(1)) >= obs - 1e-12).sum() + 1) / 200001
LAB = {"Normal":0, "Cyst":1, "Tumor":2, "Stone":3}
def ld(path, seed):
    x = pd.read_csv(path); x["seed"] = seed
    x["y"] = x.cls.map(LAB); x["cc"] = x.clean_pred == x.y
    x["collapsed"] = x["spearman"].isna() if "collapsed" not in x else x["collapsed"]
    return x[x.tier == "shared"]
D = pd.concat([ld(f"{P}/gradcam_metrics_v2.csv",0), ld(f"{P}/gradcam_metrics_v2_s1.csv",1),
               ld(f"{P}/gradcam_metrics_v2_s1_vgg.csv",1)], ignore_index=True)

# A. per model/kind/seed/eps: means, cluster CI for SSIM, collapse, clean-correct, attack success (clean-correct)
rows = []
for (m,k,s,e), x in D.groupby(["model","kind","seed","eps"]):
    cm = x.groupby("cluster").ssim.mean().values; lo, hi = boot_ci(cm)
    c = x[x.cc]
    rows.append(dict(model=m, kind=k, seed=s, eps=e, n=len(x), clean_correct=x.cc.mean(), collapse=x.collapsed.mean(),
        ssim=cm.mean(), ssim_lo=lo, ssim_hi=hi, iou10=x.iou10.mean(), iou20=x.iou20.mean(),
        attack_succ_cc=(c.adv_pred != c.y).mean() if len(c) else np.nan))
A_ = pd.DataFrame(rows).round(3); A_.to_csv(f"{P}/gradcam_summary_v2.csv", index=False)
print(A_.to_string(index=False))

# B. paired base vs def, clean-correct in both, cluster level, mean over eps
rows = []
for (m,s), x in D.groupby(["model","seed"]):
    k = x.pivot_table(index=["test_idx","eps"], columns="kind", values="cc", aggfunc="first")
    ok = k[(k["base"]==True)&(k["def"]==True)].index
    xb = x.set_index(["test_idx","eps"]).loc[ok].reset_index()
    for mt in ["ssim","iou10","iou20"]:
        p = xb.groupby(["kind","cluster"])[mt].mean().unstack(0).dropna()
        d_ = (p["def"]-p["base"]).values; lo, hi = boot_ci(d_)
        rows.append(dict(model=m, seed=s, metric=mt, n_img=len(ok), n_clusters=len(p), base=p["base"].mean(),
                         defn=p["def"].mean(), diff=d_.mean(), ci_lo=lo, ci_hi=hi, p=signflip_p(d_)))
B_ = pd.DataFrame(rows).round(3); B_.to_csv(f"{P}/gradcam_paired_all_models_v2.csv", index=False)
print(B_.to_string(index=False))

# C. figure: SSIM and collapse vs eps, 3 models x 2 seeds
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for i, m in enumerate(["cnn","vgg","resnet"]):
    for k, c in [("base","tab:red"),("def","tab:blue")]:
        for s, ls in [(0,"-"),(1,"--")]:
            r = A_[(A_.model==m)&(A_.kind==k)&(A_.seed==s)].sort_values("eps")
            if r.empty: continue
            ax[0,i].errorbar(r.eps, r.ssim, yerr=[r.ssim-r.ssim_lo, r.ssim_hi-r.ssim], color=c, ls=ls, marker="o", capsize=3, label=f"{k} s{s}")
            ax[1,i].plot(r.eps, r.collapse, color=c, ls=ls, marker="o")
    ax[0,i].set_title(f"{m}: SSIM (cluster 95% CI)"); ax[1,i].set_title(f"{m}: collapse rate")
    ax[1,i].set_xlabel("eps (/255)"); ax[0,i].set_ylim(0,1); ax[1,i].set_ylim(0,1)
ax[0,0].legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{P}/fig_gradcam_ssim_collapse_v2_all.png", dpi=200); plt.show()

# ======================================================================
# source: acc1, cell 207
# ======================================================================
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
EPS = 4
CK = {"cnn":   ("cnn_v2_augf_baseline_s{s}.pth",    "cnn_v2_augf_defended_s{s}.pth"),
      "vgg":   ("vgg_v2_augf_baseline_s{s}.pth",    "vgg_v2_augf_defended_plain_lr3e5_s{s}.pth"),
      "resnet":("resnet_v2_augf_baseline_s{s}.pth", "resnet_v2_augf_defended_plain_s{s}.pth")}
LAYER = {"cnn": lambda w: w.model.features[12], "vgg": lambda w: w.model.features[28],
         "resnet": lambda w: w.model.layer4[-1]}
NAME = {"cnn":"Custom CNN","vgg":"VGG16","resnet":"ResNet50"}
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from skimage.metrics import structural_similarity
from scipy.stats import spearmanr, ConstantInputWarning
import warnings; warnings.filterwarnings("ignore", category=ConstantInputWarning)
LAB = {"Normal":0, "Cyst":1, "Tumor":2, "Stone":3}

def margin_pgd(w, x, y, eps, steps=50):
    a = 2.5 * eps / steps
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        z = w(xa)
        other = z.clone(); other[0, y] = -1e9
        loss = other.max(1).values - z[0, y]          # margin: push true class below best other
        g, = torch.autograd.grad(loss.sum(), xa)
        xa = (xa.detach() + a * g.sign())
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()
def load_w(m, fn):
    w = build(m); ck = torch.load(f"{P}/{fn}", map_location=device)
    w.model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck); w.eval()
    for mod in w.modules():
        if isinstance(mod, torch.nn.ReLU): mod.inplace = False
    return w
def cam_of(w, layer, x, y):
    st = {}
    h = layer.register_forward_hook(lambda m, i, o: st.__setitem__("a", o))
    x = x.clone().requires_grad_(True)
    z = w(x); h.remove()
    g, = torch.autograd.grad(z[0, y], st["a"])
    cam = F.relu((g.mean((2, 3), keepdim=True) * st["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    const = (cam.max() - cam.min()) < 1e-8
    cam = np.zeros_like(cam) if const else (cam - cam.min()) / (cam.max() - cam.min())
    return cam, const, int(z.argmax(1))

def topk_iou(a, b, f):
    k = int(f * a.size)
    ia, ib = set(np.argpartition(a.ravel(), -k)[-k:]), set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

def run_gradcam_vgg(seed, ckpts, eps_list=(2, 4, 8), limit=None):
    G = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv")
    sub = G[(G.tier != "per_model") | (G.model == "vgg")].drop_duplicates("test_idx")
    if limit: sub = sub.groupby("tier").head(limit)
    rows = []
    for kind, fn in ckpts.items():
        w = build("vgg")
        ck = torch.load(f"{project_dir}/{fn}", map_location=device)
        w.model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
        w.eval()
        for m in w.modules():
            if isinstance(m, torch.nn.ReLU): m.inplace = False
        layer = w.model.features[28]
        for _, r in sub.iterrows():
            x, y = sets["test"][int(r.test_idx)][:2]
            x = x.unsqueeze(0).to(device); y = int(y)
            assert y == LAB[r["class"]], (r.test_idx, y, r["class"])
            c0, k0, p0 = cam_of(w, layer, x, y)
            for e in eps_list:
                xa = margin_pgd(w, x, y, e / 255)
                c1, k1, p1 = cam_of(w, layer, xa, y)
                col = k0 or k1
                rows.append(dict(seed=seed, model="vgg", kind=kind, eps=e, test_idx=int(r.test_idx),
                    cls=r["class"], tier=r.tier, cluster=r.cluster, clean_pred=p0, adv_pred=p1,
                    ssim=structural_similarity(c0, c1, win_size=7, data_range=1.0),
                    spearman=np.nan if col else spearmanr(c0.ravel(), c1.ravel())[0],
                    iou10=topk_iou(c0, c1, .10), iou20=topk_iou(c0, c1, .20), collapsed=col))
    return pd.DataFrame(rows)
def pick(seed, m, cls, tier):
    f = "gradcam_metrics_v2.csv" if seed == 0 else ("gradcam_metrics_v2_s1_vgg.csv" if m == "vgg" else "gradcam_metrics_v2_s1.csv")
    x = pd.read_csv(f"{P}/{f}"); x = x[(x.model==m)&(x.tier==tier)&(x.cls==cls)&(x.eps==EPS)].copy()
    x["y"] = x.cls.map(LAB); x["cc"] = x.clean_pred == x.y
    x["col"] = x.spearman.isna()
    pv = x.pivot_table(index="test_idx", columns="kind", values=["cc","col","ssim"], aggfunc="first")
    ok = pv[(pv[("cc","base")]==True)&(pv[("cc","def")]==True)&(pv[("col","base")]==False)&(pv[("col","def")]==False)]
    if ok.empty: return None
    s = ok[("ssim","def")].astype(float); med = s.median()
    return int((s - med).abs().idxmin())

def show(ax, img, cam=None, title="", collapsed=False):
    im = img[0].permute(1,2,0).cpu().numpy() if img.shape[1] == 3 else img[0,0].cpu().numpy()
    ax.imshow(im.clip(0,1), cmap="gray")
    if cam is not None and not collapsed: ax.imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.set_title(title + ("\n(collapsed)" if collapsed else ""), fontsize=8); ax.axis("off")

def fig4(seed, with_tumor):
    blocks = [(m, c, "shared") for m in ["cnn","vgg","resnet"] for c in ["Normal","Cyst","Stone"]]
    if with_tumor: blocks += [(m, "Tumor", "per_model") for m in ["cnn","vgg","resnet"]]
    W = {m: (load_w(m, CK[m][0].format(s=seed)), load_w(m, CK[m][1].format(s=seed))) for m in ["cnn","vgg","resnet"]}
    fig, axs = plt.subplots(len(blocks), 5, figsize=(11, 2.3*len(blocks)))
    for r, (m, c, tier) in enumerate(blocks):
        i = pick(seed, m, c, tier)
        if i is None:
            for a in axs[r]: a.axis("off")
            axs[r,0].set_title(f"{NAME[m]} {c}: no eligible image", fontsize=8); continue
        x, y = sets["test"][i][:2]; x = x.unsqueeze(0).to(device); y = int(y)
        wb, wd = W[m]; cells = []
        for w in (wb, wd):
            torch.manual_seed(0)
            c0, k0, _ = cam_of(w, LAYER[m](w), x, y)
            xa = margin_pgd(w, x, y, EPS/255)
            c1, k1, p1 = cam_of(w, LAYER[m](w), xa, y)
            ss = structural_similarity(c0, c1, win_size=7, data_range=1.0) if not (k0 or k1) else np.nan
            cells.append((c0, k0, c1, k1, p1, ss))
        show(axs[r,0], x, None, f"{NAME[m]} | {c} (id {i})")
        show(axs[r,1], x, cells[0][0], "Baseline clean", cells[0][1])
        show(axs[r,2], xa if False else x, cells[0][2], f"Baseline attacked\nSSIM {cells[0][5]:.2f}" if not np.isnan(cells[0][5]) else "Baseline attacked", cells[0][3])
        show(axs[r,3], x, cells[1][0], "Defended clean", cells[1][1])
        show(axs[r,4], x, cells[1][2], f"Defended attacked\nSSIM {cells[1][5]:.2f}" if not np.isnan(cells[1][5]) else "Defended attacked", cells[1][3])
    fig.suptitle(f"Grad-CAM stability, margin PGD-50, eps={EPS}/255, seed {seed}. Row image = median-SSIM rule", fontsize=10)
    plt.tight_layout(rect=[0,0,1,0.99])
    out = f"{P}/fig4_gradcam_qualitative_v2_s{seed}.png"; plt.savefig(out, dpi=150); plt.show(); print("saved", out)

fig4(0, with_tumor=True)    # main figure; Tumor rows are descriptive, per-model images
fig4(1, with_tumor=False)   # supplementary; Tumor excluded for seed 1

# ======================================================================
# source: acc1, cell 209
# ======================================================================
CAPTION = ("Grad-CAM before and after margin PGD-50 (eps=4/255), seed {s}. Each row is a different test image, "
 "so compare columns within a row, never rows between models. Image rule (same for every model): correctly classified "
 "by both the baseline and the defended model, defended map non-collapsed, defended-model SSIM closest to the class "
 "median. Attacked heatmaps are computed on the attacked input and overlaid on the clean slice. 'Collapsed' marks a "
 "constant map (drawn flat). SSIM is between the clean and attacked map of the same model. {tum}")
TUM = {0: "Tumor rows use per-model images (correct for that model only); they are descriptive and not comparable across models.",
       1: "Tumor is omitted for seed 1 (the Tumor images were chosen from seed-0 correctness)."}

def fig4(seed, with_tumor):
    blocks = [(m, c, "shared") for m in ["cnn","vgg","resnet"] for c in ["Normal","Cyst","Stone"]]
    if with_tumor: blocks += [(m, "Tumor", "per_model") for m in ["cnn","vgg","resnet"]]
    W = {m: (load_w(m, CK[m][0].format(s=seed)), load_w(m, CK[m][1].format(s=seed))) for m in ["cnn","vgg","resnet"]}
    fig, axs = plt.subplots(len(blocks), 5, figsize=(11, 2.3*len(blocks)))
    for r, (m, c, tier) in enumerate(blocks):
        i = pick(seed, m, c, tier)
        if i is None:
            for a in axs[r]: a.axis("off")
            axs[r,0].set_title(f"{NAME[m]} {c}: no eligible image", fontsize=8); continue
        x, y = sets["test"][i][:2]; x = x.unsqueeze(0).to(device); y = int(y)
        cells = []
        for w in W[m]:
            torch.manual_seed(0)
            c0, k0, _ = cam_of(w, LAYER[m](w), x, y)
            xa = margin_pgd(w, x, y, EPS/255)
            c1, k1, _ = cam_of(w, LAYER[m](w), xa, y)
            ss = structural_similarity(c0, c1, win_size=7, data_range=1.0) if not (k0 or k1) else np.nan
            cells.append((c0, k0, c1, k1, ss))
        lab = lambda t, ss: t if np.isnan(ss) else f"{t}\nSSIM {ss:.2f}"
        show(axs[r,0], x, None, f"{NAME[m]} | {c} (id {i})")
        show(axs[r,1], x, cells[0][0], "Baseline clean", cells[0][1])
        show(axs[r,2], x, cells[0][2], lab("Baseline attacked", cells[0][4]), cells[0][3])
        show(axs[r,3], x, cells[1][0], "Defended clean", cells[1][1])
        show(axs[r,4], x, cells[1][2], lab("Defended attacked", cells[1][4]), cells[1][3])
    fig.suptitle(f"Grad-CAM stability, margin PGD-50, eps={EPS}/255, seed {seed}\n"
                 "rule: both models correct, defended map non-collapsed, defended SSIM nearest class median", fontsize=9)
    plt.tight_layout(rect=[0,0,1,0.985])
    out = f"{P}/fig4_gradcam_qualitative_v2_s{seed}.png"; plt.savefig(out, dpi=150); plt.show(); print("saved", out)
    open(f"{P}/fig4_caption_s{seed}.txt", "w").write(CAPTION.format(s=seed, tum=TUM[seed])); print("caption saved")

fig4(0, with_tumor=True)
fig4(1, with_tumor=False)

# ======================================================================
# source: acc1, cell 210
# ======================================================================
fp = f"{P}/findings_for_writer.md"
t = open(fp).read()
old = "- Seed-1 ResNet50 and VGG16 baseline sweeps are 0.000 from 1/255 (checked to eps 4 unless rerun)."
assert old in t, "stale sweep line not found; edit by hand"
t = t.replace(old, "- Seed-1 ResNet50 and VGG16 baseline sweeps cover eps 0-4 only (0.000 from 1/255). Table II footnote must say so, unless they were rerun to 32/255.")
t = t.replace("Two seeds (0, 1) for Custom CNN, VGG16, ResNet50.", "Two seeds (0, 1) for Custom CNN, VGG16 and ResNet50 (all three complete). Seeds 0 and 1 are the final seeds unless the supervisor asks for more.")

t += """

## Table and figure notes (added)
- Table II (table2_adv_acc_v2.csv): worst case over PGD50-CE, APGD-DLR and margin PGD on a 500-image test subset; 'x / y' = seed 0 / seed 1. Clean columns there are SUBSET clean accuracy; full-test accuracy with cluster CIs is in table_accuracy_recall_v2.csv. FGSM rows are dropped (not run on the new split). The Recovery column is dropped (every baseline is 0.000 from 1/255, so recovery equals defended accuracy).
- Grad-CAM numbers to quote: gradcam_summary_v2.csv (cluster-level means, CIs) and gradcam_paired_all_models_v2.csv (base vs defended, images correct in both models). Do not use the earlier row-level side-by-side numbers.
- Attack success in the Grad-CAM tables = share of clean-correct images misclassified after the attack (shared tier only). Older all-row figures included clean-wrong images and are superseded.
- Fig. 4 (fig4_gradcam_qualitative_v2_s0.png main, _s1.png supplementary), eps 4/255. Captions are in fig4_caption_s0.txt and fig4_caption_s1.txt. Each row is a different image; heatmaps are computed on the attacked input and overlaid on the clean slice; collapsed maps are drawn flat. Fixed selection rule, never by appearance. Tumor rows appear for seed 0 only, are per-model, and are descriptive.
- The figures are illustrative single images. The statistics are in the paired table.

## Extra findings (added)
11. VGG16 now has two seeds. Defense test accuracy: 0.591 (seed 0), 0.658 (seed 1); differences from baseline lie inside the CIs, and the sign flips between seeds. No clean-accuracy-cost claim.
12. VGG16 defense is non-robust in both seeds (worst case at 2/255: 2.2% and 9.0%; about 0 from 8/255). Its training-time adversarial validation (0.51 in seed 1) came entirely from Normal recall (Cyst, Tumor and Stone adversarial recall were 0 at every epoch). Use the sweep numbers only.
13. VGG16 Grad-CAM: the Spearman rank correlation drops with the defense in both seeds (CIs exclude 0); SSIM drops in seed 0 (-0.24) and is flat in seed 1 (+0.01, CI spans 0); IoU20 falls in both seeds. Report as 'no stability improvement, magnitude varies by seed'.
14. Custom CNN maps stay stable under attack even when the attack succeeds (seed 1 attack success 0.94 at 8/255 with defended SSIM about 0.89). Stability under attack is not the same as resisting it.
15. ResNet50 seed 1 cannot repeat the seed-0 'fooled vs not fooled' contrast: only 1 image resisted at 2 and 4/255. State it as not testable, not as a failure.
16. Robustness 'concentrated in Normal and Cyst' is verified for seed 0 only; per-class robust accuracy for seed-1 defended models has not been computed.

## Additional limitations (added)
- Seed-1 Grad-CAM statistics use the shared tier (Normal, Cyst, Stone) only; the Tumor tier was chosen by seed-0 correctness and mostly misclassified by the seed-1 models.
- Seed-1 clean-correct on the shared tier is 0.82-1.00, so n varies; paired tables use images correct in both models and report n.
- VGG16 seed-1 Grad-CAM per-model Tumor tier has 17 images instead of 20 (deduplicated against the 3 shared_desc images). No shared-tier number is affected.
- Defended ResNet50 and VGG16 collapse rates are 7-18% (shared tier, seed 1), so non-collapsed analyses have fewer clusters (ResNet50 seed 1: 8 clusters; descriptive only).
- Record md5 of list(sub_loader.dataset.indices) in the notes (not yet done).
"""
open(fp, "w").write(t); print("updated", len(t), "chars")

# ======================================================================
# source: acc1, cell 233
# ======================================================================
import ast
P=project_dir
s = pd.read_csv(f"{P}/gradcampp_stats_v2.csv")

s["collapse"] = s["collapse"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
s["collapse_base"] = s["collapse"].apply(lambda c: c.get("base")); s["collapse_def"] = s["collapse"].apply(lambda c: c.get("def"))
s = s[s["metric"] == "ssim"]
c = pd.read_csv(f"{P}/resnet_collapse_diag_v2.csv"); save(c, "table4_resnet_collapse_diag")
sg = s[(s["metric"] == "ssim") & (s["method"] == "gradcam")].copy()
t4 = sg[["model", "seed", "collapse_base", "collapse_def"]].copy(); t4["model"] = t4["model"].map(LAB)
save(t4, "table4b_gradcam_collapse_rates")     # shared tier, constant Grad-CAM map

b = c[c["kind"] == "base"]; fig, ax = plt.subplots(figsize=(4.6, 3))
for sd, mk in zip([0, 1, 2], ["o", "s", "^"]):
    r = b[b["seed"] == sd]; ax.plot(r["eps"], r["adv_allneg"] / r["n"], marker=mk, label=f"seed {sd}")
ax.set_xlabel("ϵ (/255)"); ax.set_ylabel("Share of images, all-negative map"); ax.set_title("ResNet50 baseline"); ax.legend(frameon=False)
savefig("fig_resnet_collapse_allneg")

# ======================================================================
# source: acc1, cell 239
# ======================================================================
import matplotlib.pyplot as plt
import pandas as pd

P = project_dir
c = pd.read_csv(f"{P}/resnet_collapse_diag_v2.csv")

# Filter for the defended (def) ResNet50 model
defended_data = c[c["kind"] == "def"]

fig, ax = plt.subplots(figsize=(4.6, 3))
for sd, mk in zip([0, 1, 2], ["o", "s", "^"]):
    r = defended_data[defended_data["seed"] == sd]
    ax.plot(r["eps"], r["adv_allneg"] / r["n"], marker=mk, label=f"seed {sd}")

ax.set_xlabel("ϵ (/255)");
ax.set_ylabel("Share of images, all-negative map")
ax.set_title("ResNet50 Defended")
ax.set_ylim(-0.05, 1.05)
ax.legend(frameon=False)

# Save the figure
plt.savefig(f"{P}/plots/fig_resnet_defended_collapse_allneg.png", dpi=200, bbox_inches='tight')
plt.show()

# ======================================================================
# source: acc2, cell 202
# ======================================================================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch, torch.nn as nn

sub = pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv")
pick = pd.concat([sub[(sub.tier == "shared") & (sub["class"] == c)].head(3) for c in ["Normal", "Cyst", "Stone"]])
fig, ax = plt.subplots(len(pick), 4, figsize=(10, 2.4 * len(pick)))
stats = []
for j, n in enumerate(("cnn", "vgg", "resnet")):
    w = build(n)
    w.model.load_state_dict(torch.load(f"{project_dir}/{CK[(n,'base')]}", map_location=device, weights_only=False)["model_state_dict"])
    for m in w.modules():
        if isinstance(m, nn.ReLU): m.inplace = False
    w.eval(); layer = target_layer(n, w)
    for r_i, (_, r) in enumerate(pick.iterrows()):
        x, y = sets["test"][int(r.test_idx)]; xb = x[None].to(device)
        cam, _ = gradcam(w, layer, xb, int(y))
        if j == 0:
            ax[r_i, 0].imshow(x.permute(1, 2, 0).numpy(), cmap="gray"); ax[r_i, 0].set_title(f'{r["class"]} #{int(r.test_idx)}', fontsize=7)
        ax[r_i, j + 1].imshow(x.permute(1, 2, 0).numpy(), cmap="gray"); ax[r_i, j + 1].imshow(cam, cmap="jet", alpha=0.45)
        ax[r_i, j + 1].set_title(n, fontsize=7)
        h, wd = cam.shape; b = int(0.1 * h); m = np.ones_like(cam, bool); m[b:-b, b:-b] = False
        stats.append((n, r["class"], cam[m].sum() / (cam.sum() + 1e-8)))
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(f"{project_dir}/gradcam_clean_sanity.png", dpi=120)
s = pd.DataFrame(stats, columns=["model", "class", "border_mass"])
print(s.groupby("model").border_mass.mean().round(3))

# ======================================================================
# source: acc2, cell 205
# ======================================================================
import glob, matplotlib.pyplot as plt, numpy as np
d = df[df.tier == "shared"].copy(); d["y"] = d["cls"].map(CMAP)
rng = np.random.default_rng(0)

# 1) fooled BY the attack (clean correct, adversarial wrong)
dd = d[d.kind == "def"].copy(); dd["fooled_by_attack"] = (dd.clean_pred == dd.y) & (dd.adv_pred != dd.y)
print(dd.groupby(["model", "eps", "fooled_by_attack"]).agg(n=("ssim", "size"), ssim=("ssim", "mean"), spearman=("spearman", "mean")).round(3).to_string())

# 2) SSIM vs eps with cluster-bootstrap CIs
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for a, n in zip(ax, ("cnn", "vgg", "resnet")):
    for kind, col in (("base", "tab:red"), ("def", "tab:blue")):
        m, lo, hi = [], [], []
        for e in (2, 4, 8):
            t = d[(d.model == n) & (d.kind == kind) & (d.eps == e)].groupby("cluster").ssim.mean().values
            bs = [rng.choice(t, len(t)).mean() for _ in range(2000)]
            m.append(t.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        m, lo, hi = map(np.array, (m, lo, hi))
        a.errorbar([2, 4, 8], m, yerr=[m - lo, hi - m], marker="o", color=col, label=kind, capsize=3)
    a.set_title(n); a.set_xlabel("eps (/255)")
ax[0].set_ylabel("Grad-CAM SSIM, clean vs adversarial"); ax[0].legend()
plt.tight_layout(); plt.savefig(f"{project_dir}/fig_gradcam_ssim_v2.png", dpi=200)

# 3) collapse rate
c = d.groupby(["model", "kind", "eps"]).collapsed.mean().unstack("eps").round(3); print(c)

# 4) list the sweep files so I can build the robust-accuracy figure
print(sorted(os.path.basename(p) for p in glob.glob(f"{project_dir}/strong_sweep_*.csv")))

# ======================================================================
# source: acc2, cell 217
# ======================================================================
import matplotlib.pyplot as plt, glob, os

def cl_ci(x, n=5000):
    m = rng.choice(x, (n, len(x))).mean(1); return np.percentile(m, [2.5, 97.5])

rows = []
for (m,k,e,s), x in D.groupby(["model","kind","eps","seed"]):
    cm = x.groupby("cluster").ssim.mean().values
    lo, hi = cl_ci(cm)
    rows.append(dict(model=m, kind=k, eps=e, seed=s, ssim=cm.mean(), lo=lo, hi=hi,
                     collapse=x.collapsed.mean()))
R = pd.DataFrame(rows); R.round(3).to_csv(f"{project_dir}/gradcam_ssim_by_eps_v2.csv", index=False)

fig, ax = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
for i, m in enumerate(["cnn","resnet"]):
    for k, c in [("base","tab:red"), ("def","tab:blue")]:
        for s, ls in [(0,"-"), (1,"--")]:
            r = R[(R.model==m)&(R.kind==k)&(R.seed==s)].sort_values("eps")
            ax[0,i].errorbar(r.eps, r.ssim, yerr=[r.ssim-r.lo, r.hi-r.ssim], color=c, ls=ls,
                             marker="o", capsize=3, label=f"{k} s{s}")
            ax[1,i].plot(r.eps, r.collapse, color=c, ls=ls, marker="o")
    ax[0,i].set_title(f"{m}: SSIM (cluster 95% CI)"); ax[1,i].set_title(f"{m}: collapse rate")
    ax[1,i].set_xlabel("eps (/255)"); ax[0,i].set_ylim(0,1); ax[1,i].set_ylim(0,1)
ax[0,0].legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{project_dir}/fig_gradcam_ssim_collapse_v2.png", dpi=200); plt.show()

# sweep file headers for the robust-accuracy figure
for f in sorted(glob.glob(f"{project_dir}/strong_sweep_*.csv")):
    t = pd.read_csv(f); print(os.path.basename(f), t.shape, list(t.columns))
print(pd.read_csv(sorted(glob.glob(f"{project_dir}/strong_sweep_CNN_v2_def_plain_s1*.csv"))[0]).head(12).to_string())

# ======================================================================
# source: acc2, cell 222
# ======================================================================
import pandas as pd, matplotlib.pyplot as plt
P = project_dir

# 1. model names in the seed-0 and seed-1 Grad-CAM CSVs
s0 = pd.read_csv(f"{P}/gradcam_metrics_v2.csv")
s1 = pd.read_csv(f"{P}/gradcam_metrics_v2_s1.csv")
print("s0 models:", s0.model.unique(), "| s1 models:", s1.model.unique())

# 2. master sweep table + figure
FILES = {
 ("cnn","base",0):"CNN_v2_base_s0",     ("cnn","def",0):"CNN_v2_def_s0",
 ("cnn","base",1):"CNN_v2_base_s1",     ("cnn","def",1):"CNN_v2_def_plain_s1",
 ("vgg","base",0):"VGG_v2_base_s0_fix", ("vgg","def",0):"VGG_v2_def_plain_lr3e5_s0",
 ("vgg","base",1):"VGG_v2_base_s1",     ("vgg","def",1):"VGG_v2_def_plain_lr3e5_s1",
 ("resnet","base",0):"RES_v2_base_s0_fix", ("resnet","def",0):"RES_v2_def_plain_s0_MERGED",
 ("resnet","base",1):"RES_v2_base_s1",  ("resnet","def",1):"RES_v2_def_plain_s1",
}
rows = []
for (m, k, s), name in FILES.items():
    t = pd.read_csv(f"{P}/strong_sweep_{name}.csv")
    dup = t[t.duplicated("eps_255", keep=False)]
    if len(dup):
        print("DUPLICATE eps in", name); print(dup.to_string())
    t = t.drop_duplicates("eps_255", keep="last")
    for _, r in t.iterrows():
        rows.append(dict(model=m, kind=k, seed=s, eps=int(r.eps_255), worst=r.worst_case,
                         pgd_ce=r.PGD50_CE, apgd=r.APGD_DLR, margin=r.Margin_PGD))
S = pd.DataFrame(rows).sort_values(["model","kind","seed","eps"])
S.to_csv(f"{P}/sweep_master_v2.csv", index=False)
print(S.pivot_table(index=["model","kind","seed"], columns="eps", values="worst").round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for i, m in enumerate(["cnn","vgg","resnet"]):
    for k, c in [("base","tab:red"), ("def","tab:blue")]:
        for s, ls in [(0,"-"), (1,"--")]:
            r = S[(S.model==m)&(S.kind==k)&(S.seed==s)]
            if r.empty: continue
            ax[i].plot(r.eps, r.worst, color=c, ls=ls, marker="o", label=f"{k} s{s}")
    ax[i].set_xscale("symlog", linthresh=1)
    ax[i].set_xticks([0,1,2,4,8,16,32]); ax[i].set_xticklabels([0,1,2,4,8,16,32])
    ax[i].set_title(m); ax[i].set_xlabel("eps (/255)")
ax[0].set_ylabel("worst-case accuracy (500-image test subset)"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{P}/fig_robust_acc_vs_eps_v2.png", dpi=200); plt.show()

# ======================================================================
# source: acc2, cell 260
# ======================================================================
import glob, re, torch, torch.nn.functional as F, pandas as pd
from torch.utils.data import DataLoader
CC = "Class"
assert dfs["test"][CC].value_counts().to_dict() == {"Normal":624,"Cyst":532,"Tumor":300,"Stone":290}   # cluster split
fs = sorted(f for f in glob.glob(f"{project_dir}/*_v2_augf_*_s[012].pth")
            if not any(k in f for k in ["INVALID","INPROGRESS","OLD","rand","_cw_"]))
print(*[f.split("/")[-1] for f in fs], sep="\n")   # check this list first
dl = DataLoader(RawKidneyDataset(dfs["train"], BASE, raw_tf), batch_size=64, shuffle=False, num_workers=2)
rows = []
for f in fs:
    name = f.split("/")[-1]; m = name.split("_")[0]; seed = int(re.search(r"_s(\d)\.pth", name).group(1))
    w = build(m); sd = torch.load(f, map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd); w.model.cuda().eval()
    L = n = c = 0
    with torch.no_grad():
        for x, y in dl:
            o = w(x.cuda()); y = y.cuda()
            L += F.cross_entropy(o, y, reduction="sum").item(); c += (o.argmax(1) == y).sum().item(); n += len(y)
    rows.append(dict(model=m, kind="defended" if "defended" in name else "baseline", seed=seed,
                     train_loss=L/n, train_acc=c/n, n=n))
    print(rows[-1])
pd.DataFrame(rows).to_csv(f"{project_dir}/final_package/table_train_loss_acc.csv", index=False)

# ======================================================================
# source: acc2, cell 261
# ======================================================================
import torch, numpy as np
from torch.utils.data import DataLoader, Subset
def sub512(ds, seed=0):
    gi = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:512].tolist()
    return DataLoader(Subset(ds, gi), batch_size=32, shuffle=False)
tr512 = sub512(RawKidneyDataset(dfs["train"], BASE, raw_tf)); val512 = sub512(sets["val"])   # val512 = same 512 as in training
def clean_and_margin(w, loader, eps=4/255, steps=20):
    c = a = n = 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda(); w.eval()
        xa = margin_pgd_train(w, x, y, eps, steps=steps)
        with torch.no_grad(): c += (w(x).argmax(1) == y).sum().item(); a += (w(xa).argmax(1) == y).sum().item(); n += len(y)
    return round(c/n, 4), round(a/n, 4)
cks = {("cnn",0):"cnn_v2_augf_defended_s0", ("cnn",1):"cnn_v2_augf_defended_s1", ("cnn",2):"cnn_v2_augf_defended_s2",
       **{("resnet",s):f"resnet_v2_augf_defended_plain_s{s}" for s in range(3)},
       **{("vgg",s):f"vgg_v2_augf_defended_plain_lr3e5_s{s}" for s in range(3)}}
rows = []
for (m, s), f in cks.items():
    w = build(m); sd = torch.load(f"{project_dir}/{f}.pth", map_location="cuda", weights_only=False)
    w.model.load_state_dict(sd["model_state_dict"]); w.model.cuda().eval()
    (tc, ta), (vc, va) = clean_and_margin(w, tr512), clean_and_margin(w, val512)
    rows.append(dict(model=m, seed=s, train_clean=tc, train_adv=ta, val_clean=vc, val_adv=va)); print(rows[-1])
pd.DataFrame(rows).to_csv(f"{project_dir}/final_package/table_adv_train_vs_val.csv", index=False)

# ======================================================================
# source: acc2, cell 263
# ======================================================================
p = f"{project_dir}/final_package/table_adv_train_vs_val.csv"; t = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
t = pd.concat([t, pd.DataFrame([dict(model="vgg", seed=2, train_clean=1.0, train_adv=0.2637, val_clean=0.7832, val_adv=0.1367)])]).drop_duplicates(["model","seed"])
t.to_csv(p, index=False); print(len(t))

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
# source: acc6(1), cell 33
# ======================================================================
import pandas as pd, numpy as np, os, ast, glob
import matplotlib; import matplotlib.pyplot as plt
P = project_dir; OUT = f"{P}/final_package"; os.makedirs(OUT, exist_ok=True)
LAB = {"cnn": "Custom CNN", "vgg": "VGG16", "resnet": "ResNet50"}
MODELS = ["cnn", "vgg", "resnet"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
def save(df, name): df.to_csv(f"{OUT}/{name}.csv", index=False); print(f"\n== {name} ==\n", df.to_string(index=False))
def savefig(name): plt.tight_layout(); plt.savefig(f"{OUT}/{name}.png", dpi=300); plt.savefig(f"{OUT}/{name}.pdf"); plt.show()

# ======================================================================
# source: acc6(1), cell 36
# ======================================================================
s = pd.read_csv(f"{P}/gradcampp_stats_v2.csv")
s["collapse"] = s["collapse"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
s["collapse_base"] = s["collapse"].apply(lambda c: c.get("base")); s["collapse_def"] = s["collapse"].apply(lambda c: c.get("def"))
ss = s[s["metric"] == "ssim"].copy()
t3 = pd.DataFrame({"Model": ss["model"].map(LAB), "Seed": ss["seed"], "Method": ss["method"].map({"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++"}),
    "n images": ss["n_img"], "n clusters": ss["n_clusters"], "Baseline": ss["base"].round(3), "Defended": ss["defended"].round(3),
    "Diff (95% cluster CI)": ss.apply(lambda r: f"{r['diff']:+.3f} ({r.ci_lo:+.3f}, {r.ci_hi:+.3f})", axis=1),
    "Collapse base": ss["collapse_base"], "Collapse def": ss["collapse_def"]})
t3["_m"] = pd.Categorical(ss["model"], MODELS, ordered=True); t3 = t3.sort_values(["_m", "Method", "Seed"]).drop(columns="_m")
save(t3, "table3_ssim_defended_minus_baseline")

for met in ["spearman", "iou20"]:        # other metrics, full table (do NOT report ResNet50 Grad-CAM Spearman)
    o = s[s["metric"] == met][["model", "seed", "method", "n_img", "n_clusters", "base", "defended", "diff", "ci_lo", "ci_hi"]]
    if met == "spearman": o = o[~((o["model"] == "resnet") & (o["method"] == "gradcam"))]
    save(o.round(3), f"table3_{met}")

fig, ax = plt.subplots(figsize=(7, 3.4)); col = {"gradcam": "tab:blue", "gradcampp": "tab:orange"}
for mi, mo in enumerate(MODELS):
    for meth, off in [("gradcam", -0.22), ("gradcampp", 0.08)]:
        for sd in [0, 1, 2]:
            r = ss[(ss["model"] == mo) & (ss["method"] == meth) & (ss["seed"] == sd)]
            if r.empty: continue
            x = mi + off + sd * 0.07; v = r["diff"].iloc[0]
            ax.errorbar(x, v, yerr=[[v - r.ci_lo.iloc[0]], [r.ci_hi.iloc[0] - v]], fmt="o", ms=4, capsize=2, color=col[meth],
                        label={"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++"}[meth] if (mi == 0 and sd == 0) else None)
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[m] for m in MODELS])
ax.set_ylabel("SSIM, defended minus baseline"); ax.legend(frameon=False)
savefig("fig_ssim_diff_both_methods")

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

# ======================================================================
# source: acc6(1), cell 41
# ======================================================================
import os, glob, shutil
from PIL import Image, ImageDraw
P = project_dir; OUT = f"{P}/final_package"; os.makedirs(OUT, exist_ok=True)

for meth in ["gradcam", "gradcampp"]:
    ims = []
    for s in [0, 1, 2]:
        f = f"{P}/fig4_qualitative_v3_s{s}_{meth}.png"
        assert os.path.exists(f), f"missing {f}"
        for ext in ["png", "pdf"]:
            src = f"{P}/fig4_qualitative_v3_s{s}_{meth}.{ext}"
            if os.path.exists(src): shutil.copy(src, f"{OUT}/fig4_s{s}_{meth}.{ext}")
        ims.append(Image.open(f).convert("RGB"))
    W = max(i.width for i in ims); pad = 60
    canvas = Image.new("RGB", (W, sum(i.height + pad for i in ims)), "white"); d = ImageDraw.Draw(canvas); y = 0
    for s, i in enumerate(ims):
        d.text((10, y + 20), f"Seed {s}", fill="black"); canvas.paste(i, (0, y + pad)); y += i.height + pad
    canvas.save(f"{OUT}/fig4_all_seeds_{meth}.png", dpi=(300, 300)); print("saved fig4_all_seeds_" + meth, canvas.size)

print(sorted(f for f in os.listdir(OUT) if f.startswith("fig4")))

# ======================================================================
# Added when preparing the release (run by the author in Colab): table2 and the robust-accuracy figure.
# The original notebook cells merged every strong_sweep_*.csv and averaged seed-0 rows over old-split files,
# ablations and common-protocol runs; they were removed from this script. This version uses 9 named files.
# ======================================================================
import pandas as pd, os
import matplotlib.pyplot as plt
P = project_dir
F = {("cnn",0):"strong_sweep_CNN_v2_def_s0.csv", ("cnn",1):"strong_sweep_CNN_v2_def_plain_s1.csv", ("cnn",2):"strong_sweep_CNN_v2_def_plain_s2.csv",
     ("resnet",0):"strong_sweep_RES_v2_def_plain_s0_MERGED.csv", ("resnet",1):"strong_sweep_RES_v2_def_plain_s1.csv", ("resnet",2):"strong_sweep_RES_v2_def_plain_s2.csv",
     ("vgg",0):"strong_sweep_VGG_v2_def_plain_lr3e5_s0.csv", ("vgg",1):"strong_sweep_VGG_v2_def_plain_lr3e5_s1.csv", ("vgg",2):"strong_sweep_VGG_v2_def_plain_lr3e5_s2.csv"}
rows = []
for (m, s), fn in F.items():
    d = pd.read_csv(f"{P}/{fn}").drop_duplicates("eps_255")   # the MERGED file has eps 8 twice with identical values
    assert sorted(d["eps_255"]) == [0, 1, 2, 4, 8, 16, 32], (fn, sorted(d["eps_255"]))
    r = d.set_index("eps_255")["worst_case"]
    rows.append(dict(model=m, seed=s, **{float(e): r[e] for e in r.index}))
t = pd.DataFrame(rows)
t.to_csv(f"{P}/table2_defended_sweep_worstcase.csv", index=False)
eps = [0, 1, 2, 4, 8, 16, 32]
LAB = {"cnn": "Custom CNN", "vgg": "VGG16", "resnet": "ResNet50"}
fig, axs = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
for ax, m in zip(axs, ["cnn", "vgg", "resnet"]):
    for s, ls in zip([0, 1, 2], ["-", "--", ":"]):
        r = t[(t.model == m) & (t.seed == s)].iloc[0]
        ax.plot(eps, [r[str(float(e))] for e in eps], ls, marker="o", ms=3, label=f"seed {s}")
    ax.set_xscale("symlog", linthresh=1); ax.set_title(LAB[m]); ax.set_xlabel("eps (/255)")
axs[0].set_ylabel("Worst-case robust accuracy"); axs[0].legend(frameon=False); plt.tight_layout()
for ext in ("png", "pdf"): plt.savefig(f"{P}/fig_robust_acc_vs_eps_defended.{ext}", dpi=300, bbox_inches="tight")
