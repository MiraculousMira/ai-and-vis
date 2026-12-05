"""Step 3 - counterfactual perturbations: does the model lean on colour/texture rather than shape?

For every image we re-run the model on perturbed copies and record the change of p(TRUE class).
  grayscale     -> removes colour, keeps shape+texture
  blur (r=4,8)  -> removes fine texture (chips, fur), keeps coarse shape + colour
  patch_shuffle -> 4x4 grid shuffled: destroys global shape, keeps local colour+texture
  downscale 32  -> resolution loss (low-res hypothesis), upsampled back
  brightness    -> x0.6 / x1.4
Reading guide: big drop under patch_shuffle is expected for any model, so compare GROUPS, not absolute values.
Output: pert_results.csv, fig_perturbations.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from PIL import ImageFilter, ImageEnhance, ImageOps
from tqdm import tqdm
from common import *

rng = np.random.default_rng(0)

def gray(im): return ImageOps.grayscale(im).convert("RGB")
def blur(r): return lambda im: im.filter(ImageFilter.GaussianBlur(r))
def bright(f): return lambda im: ImageEnhance.Brightness(im).enhance(f)
def down(s): return lambda im: im.resize((s, s), Image.BILINEAR).resize(im.size, Image.BILINEAR)
def shuffle(im, g=4):
    a = np.asarray(im); h, w = a.shape[0] // g, a.shape[1] // g
    tiles = [a[i*h:(i+1)*h, j*w:(j+1)*w] for i in range(g) for j in range(g)]
    perm = rng.permutation(len(tiles)); out = a.copy()
    for k, t in enumerate(perm):
        i, j = divmod(k, g); out[i*h:(i+1)*h, j*w:(j+1)*w] = tiles[t]
    return Image.fromarray(out)

PERT = {"grayscale": gray, "blur_r4": blur(4), "blur_r8": blur(8), "patch_shuffle_4x4": shuffle,
        "downscale_32px": down(32), "brightness_x0.6": bright(.6), "brightness_x1.4": bright(1.4)}

def main(max_per_group=None):
    df = load_table(); model = load_model()
    if max_per_group:
        df = pd.concat([d.sample(min(len(d), max_per_group), random_state=0) for _, d in df.groupby("group")])
    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        base = crop_only(open_rgb(r.path))
        ims = [base] + [f(base) for f in PERT.values()]
        p = predict_pils(model, ims, cropped=True)         # ims are 224x224 crops -> normalise only
        pt = p if r.y == 1 else 1 - p
        d = dict(idx=r.name, group=r.group, true_label=r.true_label, p_true_base=pt[0])
        for k, v in zip(PERT, pt[1:]): d[f"{k}"] = v - pt[0]; d[f"{k}_pflip"] = float((p[1:][list(PERT).index(k)] >= .5) != (p[0] >= .5))
        rows.append(d)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/pert_results.csv", index=False)

    long = R.melt(id_vars=["idx", "group", "true_label"], value_vars=list(PERT), var_name="perturbation", value_name="delta_p_true")
    plt.figure(figsize=(13, 5)); sns.set_theme(style="whitegrid", context="talk", font_scale=.7)
    sns.boxplot(data=long, x="perturbation", y="delta_p_true", hue="group", showfliers=False,
                palette={"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"})
    plt.axhline(0, color="k", lw=1); plt.xticks(rotation=25); plt.ylabel("Δ p(true class) after perturbation")
    plt.title("Counterfactual perturbations by group (negative = perturbation hurts the true class)")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_perturbations.png", dpi=160); plt.close()
    print(R.groupby("group")[list(PERT)].mean().round(3).T)
    print("flip rate:\n", R.groupby("group")[[f"{k}_pflip" for k in PERT]].mean().round(3).T)

if __name__ == "__main__":
    import sys; main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
