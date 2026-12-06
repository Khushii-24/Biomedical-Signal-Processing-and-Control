"""00_make_splits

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
# source: acc1, cell 149
# ======================================================================
import pandas as pd, numpy as np, torch
from torch.utils.data import DataLoader

base = raw_test_loader.dataset.base_path
raw_tf = raw_test_loader.dataset.transform
CMAP = {"Normal": 0, "Cyst": 1, "Tumor": 2, "Stone": 3}

dfs = {s: pd.read_csv(f"{project_dir}/{s}_split_v2.csv").reset_index(drop=True) for s in ["train", "val", "test"]}
sets = {s: RawKidneyDataset(d, base, raw_tf) for s, d in dfs.items()}

# label check: first 64 labels from each dataset must equal the locked map
for s, ds_ in sets.items():
    got = torch.tensor([int(ds_[i][1]) for i in range(64)])
    want = torch.tensor([CMAP[c] for c in dfs[s].Class[:64]])
    assert (got == want).all(), f"label map mismatch in {s}"
print("label map OK")

g = torch.Generator().manual_seed(0)
train_loader_v2 = DataLoader(sets["train"], batch_size=32, shuffle=True, generator=g, num_workers=2)
val_loader_v2   = DataLoader(sets["val"],   batch_size=32, shuffle=False, num_workers=2)
test_loader_v2  = DataLoader(sets["test"],  batch_size=32, shuffle=False, num_workers=2)

# clusters per class per split
a = pd.read_csv(f"{project_dir}/split_v2_assignments.csv")
print(a.groupby(["split_v2", "Class"]).group.nunique().unstack())
print({k: len(v) for k, v in dfs.items()})

# ======================================================================
# source: acc1, cell 219
# ======================================================================
# 1) In your split cell, replace the split_v2 CSVs with these, then rebuild RawKidneyDataset, sets, dfs, val_loader_v2 exactly as before.
# VERIFY: column names must match the split_v2 CSVs; copy the loading lines from that cell.
import pandas as pd
rp = {s: pd.read_csv(f"{project_dir}/split_rand_{s}.csv") for s in ("train", "val", "test")}
print({s: len(d) for s, d in rp.items()})        # must be 8694 / 1489 / 1746
assert "group" in rp["test"].columns
print(rp["test"]["Class"].value_counts())        # Normal 732 / Cyst 481 / Tumor 334 / Stone 199

# ======================================================================
# source: acc2, cell 241
# ======================================================================
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split

full = pd.concat([dfs[s].assign(orig_split=s) for s in ("train","val","test")], ignore_index=True)
assert len(full) == 11929, len(full)
assert "group" in full.columns

LABEL = "Class"   # CHANGED from "class" to "Class" to match the capital 'C' in columns
assert full[LABEL].isin(CMAP.keys()).all(), full[LABEL].unique()   # fails if this is not the class-name column

y = full[LABEL]
tr_idx, tmp_idx = train_test_split(full.index, test_size=1489+1746, stratify=y, random_state=42)
va_idx, te_idx = train_test_split(tmp_idx, test_size=1746, stratify=y.loc[tmp_idx], random_state=42)
print({n: len(i) for n, i in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]})   # expect 8694 / 1489 / 1746
print(full.loc[te_idx][LABEL].value_counts())
print("test clusters also in train:", full.loc[te_idx, "group"].isin(full.loc[tr_idx, "group"]).mean().round(3))

for name, idx in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]:
    out = f"{project_dir}/split_rand_{name}.csv"
    assert not os.path.exists(out), out
    full.loc[idx].drop(columns="orig_split").to_csv(out, index=False)

# ======================================================================
# source: acc2, cell 242
# ======================================================================
import os
full["split_rand"] = None
full.loc[tr_idx, "split_rand"] = "train"; full.loc[va_idx, "split_rand"] = "val"; full.loc[te_idx, "split_rand"] = "test"
assert full["split_rand"].notna().all()
assert (full["y"] == full["Class"].map(CMAP)).all()      # labels via CMAP, never `target`

for name in ("train", "val", "test"):
    out = f"{project_dir}/split_rand_{name}.csv"
    if os.path.exists(out): os.remove(out)               # only the split_rand_* files, nothing else
    full[full.split_rand == name].drop(columns=["orig_split", "split_v2", "old_split", "Unnamed: 0"]).to_csv(out, index=False)
    print(name, len(full[full.split_rand == name]))

# ======================================================================
# source: acc2, cell 243
# ======================================================================
sets_v2, dfs_v2, TAG_v2 = sets, dfs, TAG          # keep so you can switch back

TAG = "_augf_rand"
dfs = {s: pd.read_csv(f"{project_dir}/split_rand_{s}.csv").reset_index(drop=True) for s in ["train", "val", "test"]}
sets = {s: RawKidneyDataset(d, base, raw_tf) for s, d in dfs.items()}
assert [len(dfs[s]) for s in ("train","val","test")] == [8694, 1489, 1746]
assert (dfs["test"]["y"] == dfs["test"]["Class"].map(CMAP)).all()

val_loader_v2  = DataLoader(sets["val"],  batch_size=32, shuffle=False, num_workers=2)
test_loader_v2 = DataLoader(sets["test"], batch_size=32, shuffle=False, num_workers=2)

# ======================================================================
# source: acc2, cell 249
# ======================================================================
N = len(tl.dataset)
cc = pd.Series([True] * len(dfs["train"]), index=dfs["train"].index)
got = np.array([int(tl.dataset[i][1]) for i in range(0, N, 20)])
exp = dfs["train"][cc]["Class"].map(CMAP).values[::20]
print(type(tl.dataset), len(got), len(exp))
print("labels identical to split_rand train order:", bool((got == exp).all()), "| agreement", (got == exp).mean().round(3))
print("sampler:", type(tl.sampler).__name__)

# ======================================================================
# source: acc2, cell 253
# ======================================================================
import pandas as pd, numpy as np, inspect
from torch.utils.data import DataLoader

dfs = {s: pd.read_csv(f"{project_dir}/split_rand_{s}.csv").reset_index(drop=True) for s in ["train","val","test"]}
CC = "class" if "class" in dfs["test"].columns else "Class"; GC = "group"   # VERIFY which name prints
sets = {s: RawKidneyDataset(d, BASE, raw_tf) for s, d in dfs.items()}
val_loader_v2 = DataLoader(sets["val"], batch_size=64, shuffle=False, num_workers=2)  # VERIFY: the name train_baseline reads
print([l.strip() for l in inspect.getsource(train_baseline).splitlines() if "val" in l.lower()][:8])  # VERIFY where val comes from

def _df_of(ds):
    while ds is not None:
        for v in vars(ds).values():
            if isinstance(v, pd.DataFrame): return v
        ds = getattr(ds, "dataset", None)
    raise RuntimeError("no DataFrame on dataset: paste list(vars(ds).keys())")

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
rand_guard()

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
# source: acc3, cell 216
# ======================================================================
import time, functools, torch, os
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"

# must be the CLUSTER split, not split_rand
assert [len(dfs[s]) for s in ("train","val","test")] == [8694, 1489, 1746]
assert list(dfs["test"]["Class"].value_counts().reindex(["Normal","Cyst","Tumor","Stone"])) == [624, 532, 300, 290], "wrong test set"
tl = make_train_loader(2); ds = tl.dataset
assert ds is sets["train"] or ds is sets.get("train_aug") or getattr(ds, "dataset", None) is sets["train"]

for p in ["resnet_v2_augf_baseline_s2.pth", "resnet_v2_augf_defended_plain_s2.pth"]:
    assert not os.path.exists(os.path.join(project_dir, p)), p

# ======================================================================
# source: acc5(1), cell 22
# ======================================================================
import hashlib, torch
rel = f"{project_dir}/release"; os.makedirs(rel, exist_ok=True)
cols = ["image_id", "Class", "y", "group"]
for s in ("train", "val", "test"):
    pd.read_csv(f"{project_dir}/{s}_split_v2.csv")[cols].to_csv(f"{rel}/split_cluster_{s}.csv", index=False)
    pd.read_csv(f"{project_dir}/split_rand_{s}.csv")[cols].to_csv(f"{rel}/split_random_{s}.csv", index=False)
ids = {s: set(pd.read_csv(f"{rel}/split_cluster_{s}.csv").image_id) for s in ("train", "val", "test")}
assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
print({s: len(v) for s, v in ids.items()})            # 8694 / 1489 / 1746

idx = [int(i) for i in torch.load(f"{project_dir}/strong_attack_subset_idx_v2.pt")]
pd.Series(idx, name="test_idx").to_csv(f"{rel}/attack_subset_test_idx.csv", index=False)
print("attack subset n:", len(idx), "md5:", hashlib.md5(",".join(map(str, idx)).encode()).hexdigest())   # record this
pd.read_csv(f"{project_dir}/gradcam_subset_v2.csv").to_csv(f"{rel}/gradcam_subset.csv", index=False)
