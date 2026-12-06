"""08_train_fit_diagnostics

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
