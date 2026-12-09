"""Step 6 - WHEN does borderline behaviour emerge?  Re-run the head-only fine-tune of step1_baseline_inference.py
(Adam lr 1e-3, bs 32, 3 epochs, same transforms) but evaluate every N steps on the test set and log p(muffin).
Needs the TRAIN folder: defaults to <project root>/data/train; override with TRAIN_ROOT=/path/to/train
Output: train_dynamics.csv (one row per checkpoint x test image), fig_training_dynamics.png
Backbone is frozen in step1 (only fc is optimised) -> features are fixed; we cache them once, so this runs in ~minutes on CPU.
"""
import os, numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from common import *

TRAIN = resolve_project_path(os.environ.get("TRAIN_ROOT", "data/train")); EVERY = int(os.environ.get("EVERY", 5)); EPOCHS = 3
tr_tf = transforms.Compose([transforms.Resize(256), transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
torch.manual_seed(0)
model = load_model(); backbone = nn.Sequential(*list(model.children())[:-1]).eval()
# NOTE: the original step1 script left the whole model in train() mode while only fc has gradients -> BatchNorm running stats
# were still updated. Here the backbone is in eval() mode (cleaner); expect small differences from model.pth.
fc = nn.Linear(2048, 2).to(DEVICE)                            # fresh head, like the original run
opt = torch.optim.Adam(fc.parameters(), lr=1e-3); loss_fn = nn.CrossEntropyLoss()

df = load_table(); ims = [crop_only(open_rgb(p)) for p in df.path]
with torch.no_grad():
    Xte = torch.cat([backbone(to_batch(ims[i:i+64], cropped=True)).flatten(1).cpu() for i in tqdm(range(0, len(ims), 64), desc="cache test feats")])

def snapshot(step):
    with torch.no_grad(): p = torch.softmax(fc(Xte.to(DEVICE)), 1)[:, 1].cpu().numpy()
    return pd.DataFrame(dict(step=step, idx=df.index, p_muffin=p))

loader = DataLoader(datasets.ImageFolder(TRAIN, tr_tf), batch_size=32, shuffle=True, num_workers=2)
snaps, step = [snapshot(0)], 0
for ep in range(EPOCHS):
    for x, yb in tqdm(loader, desc=f"epoch {ep+1}"):
        with torch.no_grad(): f = backbone(x.to(DEVICE)).flatten(1)
        opt.zero_grad(); loss_fn(fc(f), yb.to(DEVICE)).backward(); opt.step(); step += 1
        if step % EVERY == 0: snaps.append(snapshot(step))
snaps.append(snapshot(step))
S = pd.concat(snaps).merge(df[["y", "group", "fname"]], left_on="idx", right_index=True)
S["p_true"] = np.where(S.y == 1, S.p_muffin, 1 - S.p_muffin); S.to_csv(f"{OUT}/train_dynamics.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for g, c in {"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"}.items():
    d = S[S.group == g]; m = d.groupby("step").p_true.agg(["mean", "min", "max"])
    ax[0].plot(m.index, m["mean"], color=c, label=g); ax[0].fill_between(m.index, m["min"], m["max"], color=c, alpha=.12)
ax[0].set_xlabel("training step"); ax[0].set_ylabel("p(true class)"); ax[0].set_title("Groups defined by the FINAL model, tracked backwards in time"); ax[0].legend(fontsize=8)
wrong = S[S.group == "wrong"]
for f, d in wrong.groupby("fname"): ax[1].plot(d.step, d.p_true, lw=1, alpha=.8)
ax[1].axhline(.5, color="k", ls="--"); ax[1].set_xlabel("training step"); ax[1].set_title("Each final error: p(true class) over training")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_training_dynamics.png", dpi=160); plt.close()
