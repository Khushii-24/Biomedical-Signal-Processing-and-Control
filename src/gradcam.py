"""Grad-CAM / Grad-CAM++ metrics, Tumor tier, Fig. 4 code.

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
#   CAPTION
#   CFG
#   CK
#   CKP
#   EPS
#   LAB
#   LAYER
#   NAME
#   NAMES
#   P
#   QFILES
#   TUM
#   clus
#   dfs
#   plt
#   rng
#   sets
#   spearmanr
#   ssim
#   structural_similarity
#   sub

# --- gradcam: from acc6(1), cell 15  # CONFLICT: see CONFLICTS.md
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

# --- gradcampp: from acc6(1), cell 15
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

# --- gradcampp_relu: from acc6(1), cell 15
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

# --- get_layer: from acc6(1), cell 15
def get_layer(w, model):
    suffix = {"cnn": "features.12", "vgg": "features.28", "resnet": "layer4.2"}[model]
    ls = [m for n, m in w.named_modules() if n.endswith(suffix)]
    assert len(ls) == 1, (model, suffix, len(ls))
    return ls[0]

# --- target_layer: from acc7, cell 195  # CONFLICT: see CONFLICTS.md
def target_layer(n, w):
    return {"cnn": lambda: w.model.features[12], "resnet": lambda: w.model.layer4[-1]}[n]()

# --- layer_by_suffix: from acc6, cell 227
def layer_by_suffix(w, suf):
    ls = [m for n, m in w.named_modules() if n.endswith(suf)]
    assert len(ls) == 1, (suf, len(ls)); return ls[0]

# --- topk_iou: from acc6(1), cell 15  # CONFLICT: see CONFLICTS.md
def topk_iou(a, b, frac):
    k = int(frac * a.size)
    ia = set(np.argpartition(a.ravel(), -k)[-k:])
    ib = set(np.argpartition(b.ravel(), -k)[-k:])
    return len(ia & ib) / len(ia | ib)

# --- compute_gradcam_metrics: from acc6(1), cell 15  # CONFLICT: see CONFLICTS.md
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

# --- metrics_both: from acc6(1), cell 15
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

# --- run_one: from acc6(1), cell 15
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

# --- run_tumor: from acc5(1), cell 25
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

# --- run_tumor2: from acc5(1), cell 28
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

# --- tumor_ok: from acc5(1), cell 28
def tumor_ok(model, seed):
    out = {}
    for kind, pat in zip(("base", "def"), CK[model]):
        fn = pat.format(s=seed); assert os.path.exists(f"{project_dir}/{fn}"), fn
        w = build(model)
        w.model.load_state_dict(torch.load(f"{project_dir}/{fn}", map_location=device)["model_state_dict"])
        w.eval(); assert sum(m.training for m in w.modules()) == 0
        out[kind] = clean_correct_tumor(w); del w; torch.cuda.empty_cache()
    return out

# --- round_robin: from acc5(1), cell 25
def round_robin(idx, n=20):
    by = {}
    for i in sorted(idx): by.setdefault(clus[i], []).append(i)
    out = []
    while len(out) < n and any(by.values()):
        for c in sorted(by):
            if by[c] and len(out) < n: out.append(by[c].pop(0))
    return out

# --- qual_selection: from acc6(1), cell 23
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

# --- render_qual: from acc6(1), cell 23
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

# --- fig4: from acc7, cell 204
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

# --- cam_of: from acc7, cell 202  # CONFLICT: see CONFLICTS.md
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

# --- cam_allneg: from acc6, cell 222
def cam_allneg(w, x, y):
    # True if the pre-ReLU weighted sum is <= 0 everywhere (Grad-CAM becomes an all-zero map), fixed TRUE class
    tgt = [m for n, m in w.named_modules() if n.endswith("layer4.2")][0]        # = layer4[-1]
    st = {}
    h = tgt.register_forward_hook(lambda m, i, o: st.__setitem__("A", o))
    x = x.clone().requires_grad_(True)
    z = w(x); h.remove()
    A = st["A"]
    G, = torch.autograd.grad(z.gather(1, y[:, None])[:, 0].sum(), A)
    pre = (G.mean((2, 3), keepdim=True) * A).sum(1)
    return (pre.flatten(1) <= 0).all(1).cpu().numpy(), z.argmax(1).cpu().numpy()

# --- gradcam_stats: from acc6, cell 221
def gradcam_stats(fname):
    df = pd.read_csv(f"{project_dir}/{fname}")
    df["cls_i"] = df["cls"].map(CMAP); assert df["cls_i"].notna().all()
    df["collapsed"] = df["spearman"].isna()
    df["clean_ok"] = df["clean_pred"] == df["cls_i"]
    print(fname, "| clean acc on subset:", df.groupby("kind").clean_ok.mean().round(3).to_dict())
    print("collapse rate:\n", df.groupby(["kind","eps"])["collapsed"].mean().round(3).unstack())
    cc = df[df.clean_ok]
    print("attack success (clean-correct):\n", (cc.adv_pred != cc.cls_i).groupby([cc.kind, cc.eps]).mean().round(3).unstack())
    okg = cc.groupby(["test_idx","kind"]).size().unstack()
    ok = okg.dropna().index if {"base","def"} <= set(okg.columns) else pd.Index([])
    d = df[df.test_idx.isin(ok)]
    print(f"clean-correct under both: {len(ok)} of {df.test_idx.nunique()} | clusters: {d.cluster.nunique()}")
    for m in ["ssim","spearman","iou20"]:
        print(m, cl_paired(d, m))
    nc = d.pivot_table(index=["test_idx","eps"], columns="kind", values="collapsed", aggfunc="first").reset_index()
    nc = nc[(nc["base"]==False)&(nc["def"]==False)][["test_idx","eps"]]
    d_nc = d.merge(nc, on=["test_idx","eps"])
    print(f"non-collapsed pairs: {len(nc)} | clusters: {d_nc.cluster.nunique()}")
    print("ssim non-collapsed:", cl_paired(d_nc, "ssim"))
    dd = d[d.kind=="def"].copy(); dd["fooled"] = dd.adv_pred != dd.cls_i
    print("defended SSIM by fooled:\n", dd.groupby(["eps","fooled"])["ssim"].agg(["mean","count"]).round(3))

# --- run_gradcam_vgg: from acc7, cell 202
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

# --- compute_background_fraction: from acc7, cell 52
def compute_background_fraction(rgb_img, grayscale_cam, bg_threshold=0.06):
    """Body vs background mask from raw pixel intensity (CT background is near-black).
    Returns fraction of total CAM 'energy' falling on background pixels."""
    intensity = rgb_img.mean(axis=2)  # rgb_img is already 0-1 range, H x W x 3
    background_mask = (intensity < bg_threshold).astype(np.float32)
    total_energy = grayscale_cam.sum()
    if total_energy == 0:
        return 0.0
    bg_energy = (grayscale_cam * background_mask).sum()
    return bg_energy / total_energy

# --- set_cfg: from acc6(1), cell 21
def set_cfg(inplace_off=True, det=True):
    torch.backends.cudnn.deterministic = det
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(det, warn_only=True)
    CFG["inplace_off"], CFG["det"] = inplace_off, det

# --- assert_cfg: from acc6(1), cell 21
def assert_cfg(w):
    if CFG["inplace_off"]:
        bad = [n for n, m in w.model.named_modules() if isinstance(m, nn.ReLU) and m.inplace]
        assert not bad, f"inplace ReLU still on: {bad[:3]}"
    assert torch.backends.cudnn.deterministic == CFG["det"] and not torch.backends.cudnn.benchmark

# --- _guard: from acc6(1), cell 21
def _guard(fn):
    def g(w, *a, **k):
        assert_cfg(w); return fn(w, *a, **k)
    g.__name__ = fn.__name__
    return g

# --- recompute: from acc6(1), cell 27
def recompute(model, seed, kind):
    set_cfg(True, True)
    w = build(model)
    sd = torch.load(f"{project_dir}/{CKP[(model,kind)].format(s=seed)}", map_location="cuda")
    w.model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd)
    w.eval() # Fix: Put the outer wrapper and all inner submodules into eval mode
    out = metrics_both(w, sub, sets["test"], 4, kind, model, seed)
    out = pd.DataFrame(out) if not isinstance(out, pd.DataFrame) else out
    del w; torch.cuda.empty_cache()
    return out

# --- signflip_p: from acc7, cell 200  # CONFLICT: see CONFLICTS.md
def signflip_p(x):
    x = np.asarray(x); obs = abs(x.mean())
    s = rng.choice([1,-1], (200000, len(x)))
    return ((np.abs((s*x).mean(1)) >= obs - 1e-12).sum() + 1) / 200001

# --- grad_check: from acc7, cell 157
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
