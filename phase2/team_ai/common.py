"""Shared helpers for Phase II (AI-aided pair).

One model, one preprocessing, used by every script:
  model.pth  == resnet50 (ImageNet init) + fc(2048->2), head-only fine-tune,
  Resize(256) -> CenterCrop(224) -> Normalize.   (see step1_baseline_inference.py)
Class index: 0 = chihuahua, 1 = muffin.   p_muffin = softmax(logits)[:, 1].
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Resolve paths from this file, not from the caller's working directory.
# common.py is phase2/team_ai/common.py, so three parents is the project root.
SCRIPT_DIR = str(Path(__file__).resolve().parent)
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


def resolve_project_path(value, default_base=PROJECT_ROOT):
    """Resolve absolute paths as-is; resolve relative paths from the project root."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(default_base) / path
    return str(path.resolve())


# cuda (NVIDIA) -> mps (Apple Silicon) -> cpu.  Force with  DEVICE=cpu  if mps misbehaves.
def _pick_device():
    forced = os.environ.get("DEVICE")
    if forced: return torch.device(forced)
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")
DEVICE = _pick_device()
CLASSES = ["chihuahua", "muffin"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Output locations (override with env vars if you like)
MODEL_PATH = resolve_project_path(os.environ.get("MODEL_PATH", "model.pth"))
CSV_PATH = resolve_project_path(os.environ.get("EVAL_CSV", "model_eval_results.csv"))
DATA_ROOT = resolve_project_path(os.environ.get("DATA_ROOT", "data/test"))
OUT = resolve_project_path(os.environ.get("P2_OUT", os.path.join(SCRIPT_DIR, "phase2_out")))
os.makedirs(OUT, exist_ok=True)

# Borderline band on p(muffin). Everything outside it is "confident".
BAND = (0.10, 0.90)

preprocess = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
# the same crop WITHOUT tensor/normalize, for LIME/SHAP/perturbations (uint8 HxWx3)
crop_only = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


def load_model(path=MODEL_PATH, device=DEVICE):
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()          # eval() matters: BatchNorm must use running stats


def fix_path(p):
    """CSV has Windows paths like '../../data/test\\chihuahua\\img_0_1.jpg'.
    Rebuild as DATA_ROOT/<class>/<file>."""
    parts = str(p).replace("\\", "/").split("/")
    return os.path.join(DATA_ROOT, parts[-2], parts[-1])


def load_eval_df():
    df = pd.read_csv(CSV_PATH)
    df["path"] = df["filepath"].map(fix_path)
    df["fname"] = df["path"].map(os.path.basename)
    df["src"] = df["fname"].str.extract(r"img_(\d+)_")[0].astype(float).astype("Int64")
    df["y"] = (df["true_label"] == "muffin").astype(int)
    return df


def open_rgb(path):
    return Image.open(path).convert("RGB")


norm224 = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])   # for images ALREADY cropped to 224


def to_batch(pil_list, device=DEVICE, cropped=False):
    """cropped=False: raw images -> Resize(256)+CenterCrop(224)+Normalize (the inference pipeline).
    cropped=True : images that already went through crop_only (224x224) -> Normalize only (no 2nd resize!)."""
    f = norm224 if cropped else preprocess
    return torch.stack([f(im) for im in pil_list]).to(device)


@torch.no_grad()
def predict_pils(model, pil_list, bs=64, cropped=False):
    """-> p_muffin array for a list of PIL images (already any size)."""
    out = []
    for i in range(0, len(pil_list), bs):
        out.append(torch.softmax(model(to_batch(pil_list[i:i + bs], cropped=cropped)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def group_of(p_muffin, y, band=BAND):
    """confident-correct / borderline-correct / wrong  (wrong = misclassified)."""
    pred = (p_muffin >= 0.5).astype(int)
    wrong = pred != y
    border = (p_muffin > band[0]) & (p_muffin < band[1])
    return np.where(wrong, "wrong", np.where(border, "borderline-correct", "confident-correct"))


def load_table():
    """per_image.parquet from step 1 if present, else a CSV-only table (probabilities + source id, no metadata)."""
    for f, rd in [(f"{OUT}/per_image.parquet", pd.read_parquet), (f"{OUT}/per_image.pkl", pd.read_pickle)]:
        if os.path.exists(f):
            return rd(f)
    df = load_eval_df()
    df["p_muffin"] = np.where(df.predicted_label == "muffin", df.confidence, 1 - df.confidence)
    pc = df.p_muffin.clip(1e-9, 1 - 1e-9)
    df["margin"] = np.log(pc / (1 - pc))
    df["pred"] = (df.p_muffin >= .5).astype(int)
    df["correct"] = df.pred == df.y
    df["p_true"] = np.where(df.y == 1, df.p_muffin, 1 - df.p_muffin)
    df["group"] = group_of(df.p_muffin.values, df.y.values)
    df["borderline"] = (df.p_muffin > BAND[0]) & (df.p_muffin < BAND[1])
    return df
