"""Checkpoint evaluation and cluster-bootstrap statistics.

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
#   BASE
#   EPS
#   G
#   GC
#   LAB
#   P
#   Y
#   connected_components
#   coo_matrix
#   dist
#   emb
#   ind
#   layer
#   raw_tf
#   recall_score
#   rng
#   sets
#   ssim
#   test_loader_v2
#   tum_idx
#   val_loader_v2
#   w
#   wilcoxon
#   x
#   yt

# --- eval_ckpt: from acc6(1), cell 13  # CONFLICT: see CONFLICTS.md
def eval_ckpt(name, filename):
    ck = torch.load(f"{project_dir}/{filename}", map_location=device)
    w = build(name); w.model.load_state_dict(ck['model_state_dict']); w.eval()
    P = predict(w, test_loader_v2); acc = (P == Y).mean(); rec = [(P[Y == c] == c).mean() for c in range(4)]
    ci_a, ci_t = cluster_boot(P, Y, G)
    print(f"{filename} (epoch {ck.get('epoch')})  TEST acc {acc:.4f}  CI [{ci_a[0]:.3f}, {ci_a[1]:.3f}]")
    print("  recall:", {CLASSES[c]: round(float(r), 3) for c, r in enumerate(rec)}, f"| Tumor CI [{ci_t[0]:.3f}, {ci_t[1]:.3f}]")
    print(confusion_matrix(Y, P)); return w

# --- eval_ckpt2: from acc2, cell 255  # CONFLICT: see CONFLICTS.md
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

# --- rand_guard: from acc2, cell 253
def rand_guard():
    ref = {s: pd.read_csv(f"{project_dir}/split_rand_{s}.csv").reset_index(drop=True) for s in ["train","val","test"]}
    cc = "class" if "class" in ref["test"].columns else "Class"
    cnt = ref["test"][cc].value_counts().to_dict()
    assert cnt == {"Normal":732,"Cyst":481,"Tumor":334,"Stone":199}, cnt
    ov = len(set(ref["test"][GC]) & set(ref["train"][GC])) / ref["test"][GC].nunique()
    assert ov > 0.9, ov
    live = {"sets.train": sets["train"], "sets.val": sets["val"], "sets.test": sets["test"],
            "train_loader": make_train_loader(0).dataset, "val_loader": val_loader_v2.dataset}
    for k, ds in live.items():
        s = k.split(".")[-1].split("_")[0]
        d = _df_of(ds)
        assert len(d) == len(ref[s]) and d[GC].tolist() == ref[s][GC].tolist(), f"{k} is NOT the random {s} split"
    print("RAND GUARD OK | test counts", cnt, "| overlap", round(ov, 4))

# --- predict: from acc6(1), cell 13
def predict(w, loader):
    w.eval(); P = []
    for x, y in loader: P.append(w(x.to(device)).argmax(1).cpu())
    return torch.cat(P).numpy()

# --- acc_on: from acc5(1), cell 17  # CONFLICT: see CONFLICTS.md
def acc_on(loader, m):
    P, T = [], []
    with torch.no_grad():
        for xb, yb in loader:
            P.append(m(xb.to(device)).argmax(1).cpu()); T.append(yb)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    return round((P == T).mean(), 4)

# --- acc_under: from acc7, cell 130
def acc_under(wrapped, loader, make_atk):
    wrapped.eval(); ok = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        xa = make_atk(wrapped)(x, y)
        with torch.no_grad():
            ok += (wrapped(xa).argmax(1) == y).sum().item()
        n += y.numel()
    return ok / n

# --- acc_with_bn_train: from acc7, cell 133
def acc_with_bn_train(wrapped, loader):
    wrapped.eval()
    for m in wrapped.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.train()                      # batch stats, running stats get updated -> use a copy
    ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            ok += (wrapped(x).argmax(1) == y).sum().item(); n += y.numel()
    return ok / n

# --- clean_acc: from acc7, cell 118
def clean_acc(wrapped, loader):
    wrapped.eval(); ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            ok += (wrapped(x).argmax(1) == y).sum().item(); n += y.numel()
    return ok / n

# --- preds: from acc7, cell 132  # CONFLICT: see CONFLICTS.md
def preds(wrapped, loader):
    P, Y = [], []
    wrapped.eval()
    with torch.no_grad():
        for x, y in loader:
            P.append(wrapped(x.to(device)).argmax(1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

# --- sub512: from acc2, cell 261
def sub512(ds, seed=0):
    gi = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:512].tolist()
    return DataLoader(Subset(ds, gi), batch_size=32, shuffle=False)

# --- cluster_boot: from acc6(1), cell 13  # CONFLICT: see CONFLICTS.md
def cluster_boot(P, Y, G, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(G); idx = [np.where(G == g)[0] for g in ug]
    corr = np.array([(P[i] == Y[i]).sum() for i in idx]); tot = np.array([len(i) for i in idx])
    tc = np.array([((P[i] == Y[i]) & (Y[i] == 2)).sum() for i in idx]); tn = np.array([(Y[i] == 2).sum() for i in idx])
    A, T = [], []
    for _ in range(n):
        s = rng.integers(0, len(ug), len(ug)); A.append(corr[s].sum() / tot[s].sum())
        if tn[s].sum() > 0: T.append(tc[s].sum() / tn[s].sum())
    return np.percentile(A, [2.5, 97.5]), np.percentile(T, [2.5, 97.5])

# --- boot: from acc5(1), cell 42
def boot(df, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed); u = df.cluster.unique(); g = {k: df[df.cluster == k] for k in u}
    v = [fn(pd.concat([g[k] for k in rng.choice(u, len(u))])) for _ in range(B)]
    return np.nanpercentile(v, [2.5, 97.5])

# --- boot_ci: from acc5(1), cell 41  # CONFLICT: see CONFLICTS.md
def boot_ci(yt, yp, g, B=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}; out = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        out.append(balanced_accuracy_score(yt[ii], yp[ii]))
    return np.percentile(out, [2.5, 97.5])

# --- cl_ci: from acc5(1), cell 16  # CONFLICT: see CONFLICTS.md
def cl_ci(d, metric, B=10000, seed=0):
    g = d.groupby(["cluster","kind"])[metric].mean().unstack().dropna()
    if not {"base","def"} <= set(g.columns) or len(g) < 2: return None
    diff = (g["def"] - g["base"]).values
    rng = np.random.default_rng(seed)
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return len(diff), round(g["base"].mean(),3), round(g["def"].mean(),3), round(diff.mean(),3), round(lo,3), round(hi,3)

# --- cl_mean: from acc5(1), cell 50
def cl_mean(d): return d.groupby("cluster").enrich.mean()

# --- cl_paired: from acc6, cell 221  # CONFLICT: see CONFLICTS.md
def cl_paired(d, metric, B=10000, seed=0):
    g = d.groupby(["cluster","kind"])[metric].mean().unstack().dropna()
    if not {"base","def"} <= set(g.columns) or len(g) == 0: return "no pairs"
    diff = (g["def"] - g["base"]).values
    rng = np.random.default_rng(seed)
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(B)]
    return dict(n_clusters=len(diff), base=round(g["base"].mean(),3), defended=round(g["def"].mean(),3),
                diff=round(diff.mean(),3), ci=np.percentile(bs,[2.5,97.5]).round(3).tolist())

# --- clus_ci: from acc5(1), cell 30
def clus_ci(yt, p, g, B=2000, seed=0):
    rr = np.random.default_rng(seed); gs = np.unique(g); idx = {k: np.where(g == k)[0] for k in gs}; bs = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rr.choice(gs, len(gs))]); bs.append(balanced_accuracy_score(yt[ii], p[ii]))
    return np.percentile(bs, [2.5, 97.5]).round(3)

# --- paired: from acc2, cell 226
def paired(df, metric, label):
    rows = []
    for m in ["cnn", "resnet"]:
        g = df[df.model == m].groupby(["kind","cluster"])[metric].mean().unstack(0).dropna()
        if len(g) < 2: continue
        diff = (g["def"] - g["base"]).values
        lo, hi = boot_ci(diff)
        rows.append(dict(set=label, model=m, metric=metric, n_clusters=len(g),
                         base=g["base"].mean(), defn=g["def"].mean(), diff=diff.mean(),
                         ci_lo=lo, ci_hi=hi, p=signflip_p(diff),
                         dz=diff.mean()/diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan))
    r = pd.DataFrame(rows)
    if len(r): r["p_holm"] = np.minimum(1, r.p.rank(method="first").rsub(len(r)+1) * r.p)  # 2 models
    return r

# --- paired_v: from acc2, cell 226
def paired_v(x, metric, label, seed):
    p = x.groupby(["kind","cluster"])[metric].mean().unstack(0).dropna()
    if len(p) < 2: return None
    diff = (p["def"] - p["base"]).values; lo, hi = boot_ci(diff)
    return dict(seed=seed, set=label, metric=metric, n_img=len(x)//2, n_clusters=len(p),
                base=p["base"].mean(), defn=p["def"].mean(), diff=diff.mean(),
                ci_lo=lo, ci_hi=hi, p=signflip_p(diff))

# --- compare: from acc2, cell 203
def compare(d, metric, n):
    t = d[d.model == n].groupby(["cluster", "kind"])[metric].mean().unstack("kind").dropna()
    diff = (t["def"] - t["base"]).values
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
    nz = diff[diff != 0]
    p = wilcoxon(nz).pvalue if len(nz) > 5 else np.nan
    return dict(model=n, metric=metric, clusters=len(diff), base=t["base"].mean(), defn=t["def"].mean(),
                mean_diff=diff.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                dz=diff.mean() / (diff.std(ddof=1) + 1e-12), p=p)

# --- summ: from acc2, cell 201
def summ(g):
    ok = g[~g.collapse]
    return pd.Series(dict(n=len(g), n_clusters=g.cluster.nunique(),
        succ=g.succ.mean(), collapse=g.collapse.mean(),
        ssim=g.ssim.mean(), ssim_nc=ok.ssim.mean(),
        spear_nc=ok.spearman.mean(), iou10_nc=ok.iou10.mean()))

# --- cluster: from acc7, cell 142
def cluster(t):
    r, c = [], []
    for i in range(len(emb)):
        for d, j in zip(dist[i, 1:], ind[i, 1:]):
            if d < t: r.append(i); c.append(j)
    adj = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(emb), len(emb)))
    return connected_components(adj, directed=False), r, c

# --- pick: from acc7, cell 203  # CONFLICT: see CONFLICTS.md
def pick(seed, m, cls, tier):
    f = "gradcam_metrics_v2.csv" if seed == 0 else ("gradcam_metrics_v2_s1_vgg.csv" if m == "vgg" else "gradcam_metrics_v2_s1.csv")
    x = pd.read_csv(f"{P}/{f}"); x = x[(x.model==m)&(x.tier==tier)&(x.cls==cls)&(x.eps==EPS)].copy()
    x["y"] = x.cls.map(LAB); x["cc"] = x.clean_pred == x.y
    x["col"] = x.spearman.isna()
    pv = x.pivot_table(index="test_idx", columns="kind", values=["cc","col","ssim"], aggfunc="first")
    ok = pv[(pv[("cc","base")]==True) & (pv[("cc","def")]==True) & (pv[("col","def")]==False)]
    if ok.empty:
        ok = pv[(pv[("cc","base")]==True) & (pv[("col","def")]==False)]
        if not ok.empty: print(f"{m} {cls}: fallback, baseline-correct only")
    if ok.empty:
        print(f"{m} {cls}: still no eligible image"); return None
    s = ok[("ssim","def")].astype(float); med = s.median()
    return int((s - med).abs().idxmin())

# --- _df_of: from acc2, cell 253
def _df_of(ds):
    while ds is not None:
        for v in vars(ds).values():
            if isinstance(v, pd.DataFrame): return v
        ds = getattr(ds, "dataset", None)
    raise RuntimeError("no DataFrame on dataset: paste list(vars(ds).keys())")

# --- one: from acc6(1), cell 19
def one(eps=4):
    torch.manual_seed(100000 + eps)                     # fixed seed, same for all runs
    cam_c, _ = gradcam(w, layer, x, yt)
    xa = margin_pgd_train(w, x, yt, eps/255, steps=50)
    cam_a, _ = gradcam(w, layer, xa, yt)
    return ssim(cam_c, cam_a, data_range=1.0, win_size=7)

# --- cmp: from acc6(1), cell 27
def cmp(new, old_file, model, seed, kind, method):
    o = pd.read_csv(f"{project_dir}/{old_file}")
    if "method" in o.columns: o = o[o["method"] == method]
    if "model" in o.columns: o = o[o["model"] == model]
    if "seed" in o.columns: o = o[o["seed"] == seed]
    o = o[(o["kind"] == kind) & (o["eps"] == 4) & (o["tier"] == "shared")]
    m = new[new["method"] == method].merge(o, on="test_idx", suffixes=("_new","_old"))
    d = (m["ssim_new"] - m["ssim_old"]).abs().dropna()
    cm = lambda c: m.groupby("cluster_new" if "cluster_new" in m else "cluster")[c].mean().mean()
    print(f"{model} s{seed} {kind} {method}: n={len(d)} median|diff|={d.median():.3f} "
          f"max={d.max():.3f} within.05={(d<=.05).mean():.2f} | cluster-mean new {cm('ssim_new'):.3f} old {cm('ssim_old'):.3f}")

# --- both: from acc7, cell 199
def both(m,k,e): return " / ".join("n/a" if np.isnan(v) else f"{v:.1f}" for v in (g(m,k,0,e), g(m,k,1,e)))

# --- clean_correct_tumor: from acc5(1), cell 25
def clean_correct_tumor(w):
    dl = DataLoader(Subset(sets["test"], tum_idx), batch_size=32, shuffle=False)
    P = []
    with torch.no_grad():
        for xb, yb in dl: P.append(w(xb.to(device)).argmax(1).cpu())
    P = torch.cat(P).numpy()
    return [i for i, p in zip(tum_idx, P) if p == CMAP["Tumor"]]
