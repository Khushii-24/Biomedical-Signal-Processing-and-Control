"""01_train_baseline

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
# source: acc1, cell 152
# ======================================================================
cnn_b0 = train_baseline("cnn", seed=0, epochs=25, lr=1e-3)
print("TEST:", eval_clean(cnn_b0, test_loader_v2))

# ======================================================================
# source: acc1, cell 154
# ======================================================================
from torchvision import transforms
aug_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
sets["train_aug"] = RawKidneyDataset(dfs["train"], base, aug_tf)

def make_train_loader(seed):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(sets["train_aug"], batch_size=32, shuffle=True, generator=g, num_workers=2)

TAG = "_aug"
cnn_b0 = train_baseline("cnn", seed=0, epochs=30, lr=3e-4)

# ======================================================================
# source: acc1, cell 155
# ======================================================================
TAG = "_aug2"
cnn_b0 = train_baseline("cnn", seed=0, epochs=30, lr=3e-4)

# ======================================================================
# source: acc1, cell 157
# ======================================================================
assert not torch.equal(sets["train_aug"][0][0], sets["train_aug"][0][0]), "augmentation is OFF, stop"

TAG = "_augf"
cnn_b0 = train_baseline("cnn", seed=0, epochs=30, lr=3e-4)
eval_ckpt("cnn", "cnn_v2_augf_baseline_s0.pth")

cnn_d0 = adversarial_train("cnn", seed=0, epochs=25, lr=1e-4)
eval_ckpt("cnn", "cnn_v2_augf_defended_s0.pth")

# ======================================================================
# source: acc1, cell 162
# ======================================================================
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
TAG = "_augf"
vgg_b0 = train_baseline("vgg", seed=0, epochs=10, lr=1e-5)
_ = eval_ckpt("vgg", "vgg_v2_augf_baseline_s0.pth")
grad_check(vgg_b0, test_loader_v2)

# ======================================================================
# source: acc1, cell 181
# ======================================================================
import time
TAG = "_augf"
# pitfall 1: confirm the augmented loader is active
print("augmentation active:", sets["train_aug"] is not None)  # or whatever your check cell prints
t0 = time.time()
res_b0 = train_baseline("resnet", seed=0, epochs=15, lr=1e-4)
print(f"ResNet50 baseline took {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s0.pth")

# ======================================================================
# source: acc1, cell 214
# ======================================================================
import time, functools, torch, os
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"

# guard: never overwrite
for p in ["vgg_v2_augf_baseline_s2.pth", "vgg_v2_augf_defended_plain_lr3e5_s2.pth"]:
    assert not os.path.exists(os.path.join(project_dir, p)), p

# 1) baseline s2 (use the SAME call you used for vgg s0/s1)
t0 = time.time()
_ = train_baseline("vgg", 2, epochs=10, lr=1e-5)   # FIXED: added epochs and lr
print(f"VGG16 baseline s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_baseline_s2.pth")

# 2) defense s2 (run as a separate cell so a cut doesn't lose the baseline)
t0 = time.time()
_ = adversarial_train_v3("vgg", 2, 10, lr=3e-5, variant="plain_lr3e5", warmup=1, use_cw=False)
print(f"VGG16 defense s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_defended_plain_lr3e5_s2.pth")

# ======================================================================
# source: acc1, cell 230
# ======================================================================
for lr, tg in [(3e-5, "_common_lr3e5"), (1e-4, "_common_lr1e4")]:
    TAG = tg
    train_baseline(MODEL, 0, 15, lr)

# ======================================================================
# source: acc2, cell 207
# ======================================================================
import time
TAG = "_augf"
t0 = time.time()
_ = train_baseline("cnn", seed=1, epochs=30, lr=3e-4)
print(f"CNN baseline s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_baseline_s1.pth")

# ======================================================================
# source: acc2, cell 210
# ======================================================================
import time
TAG = "_augf"
print("augmentation active:", sets["train_aug"] is not None)
t0 = time.time()
_ = train_baseline("resnet", seed=1, epochs=15, lr=1e-4)
print(f"ResNet50 baseline s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s1.pth")

# ======================================================================
# source: acc2, cell 218
# ======================================================================
import time, functools, torch
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"
t0 = time.time()
_ = train_baseline(  epochs=10, lr=1e-5)
print(f"VGG16 baseline s1: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("vgg", "vgg_v2_augf_baseline_s1.pth")

# ======================================================================
# source: acc2, cell 250
# ======================================================================
TAG = "_augf_rand"
train_baseline("cnn", 0, epochs=30, lr=3e-4)       # then "vgg", then "resnet"; one at a time

# ======================================================================
# source: acc2, cell 254
# ======================================================================
import inspect, os
print(inspect.signature(train_baseline))   # VERIFY: paste this if the call below fails

TAG = "_augf_rand"
rand_guard()                                # must print RAND GUARD OK

RECIPE = {"cnn": dict(epochs=30, lr=3e-4),
          "vgg": dict(epochs=10, lr=1e-5),
          "resnet": dict(epochs=15, lr=1e-4)}

def train_rand(model, seed=0):
    rand_guard()
    assert TAG == "_augf_rand", TAG
    out = f"{project_dir}/{model}_v2{TAG}_baseline_s{seed}.pth"
    assert not os.path.exists(out), f"exists, rename first: {out}"
    r = RECIPE[model]
    train_baseline(model, seed, r["epochs"], r["lr"])   # VERIFY argument order against the printed signature
    assert os.path.exists(out), f"expected checkpoint missing: {out}; ls project_dir for the actual name"

train_rand("cnn", 0)

# ======================================================================
# source: acc3, cell 212
# ======================================================================
import time, functools, torch, os
torch.load = functools.partial(torch.load, weights_only=False)
TAG = "_augf"

for p in ["cnn_v2_augf_baseline_s2.pth", "cnn_v2_augf_defended_s2.pth"]:
    assert not os.path.exists(os.path.join(project_dir, p)), p

t0 = time.time()
_ = train_baseline("cnn", 2, epochs=30, lr=3e-4)
print(f"CNN baseline s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("cnn", "cnn_v2_augf_baseline_s2.pth")

# ======================================================================
# source: acc3, cell 217
# ======================================================================
t0 = time.time()
_ = train_baseline("resnet", 2, epochs=15, lr=1e-4)   # VERIFY: same call as your resnet s0/s1 baseline
print(f"ResNet50 baseline s2: {(time.time()-t0)/60:.1f} min")
_ = eval_ckpt("resnet", "resnet_v2_augf_baseline_s2.pth")
