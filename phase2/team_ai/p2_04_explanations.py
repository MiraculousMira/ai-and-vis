"""Step 4 - Grad-CAM, LIME and SHAP on a stratified sample + agreement between methods.

Sample = N images per group (confident-correct / borderline-correct / wrong), per class where possible.
All three methods are reduced to a 14x14 non-negative "evidence map for the predicted class", then compared:
  - centre_mass : share of attribution inside the central 50% box (object-in-centre vs background/border)
  - top20_iou   : IoU of the 20% most important cells between two methods
  - spearman    : rank correlation of the maps between two methods
Run:  python p2_04_explanations.py 8      (8 images per group; LIME/SHAP are slow on CPU)
Output: expl_maps.npz (maps for the dashboard), expl_metrics.csv, fig_expl_agreement.png, fig_expl_examples.png
"""
import sys, numpy as np, pandas as pd, torch, torch.nn.functional as F, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import spearmanr
from skimage.segmentation import slic
from tqdm import tqdm
from common import *

G = 14   # common grid


def to_grid(m):
    m = torch.as_tensor(m, dtype=torch.float32)[None, None]
    m = F.adaptive_avg_pool2d(m, G)[0, 0].numpy()
    m = np.clip(m, 0, None)
    return m / (m.sum() + 1e-12)


# ---------- Grad-CAM (layer4, class = predicted class) ----------
def gradcam(model, x, cls):
    st = {}
    def fwd(m, i, o):
        st["a"] = o
        o.register_hook(lambda g: st.__setitem__("g", g))   # NB: a forward hook must return None, not the handle
    h = model.layer4.register_forward_hook(fwd)
    model.zero_grad(); out = model(x); out[0, cls].backward()
    h.remove()
    w = st["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * st["a"]).sum(1, keepdim=True)).detach()
    return F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


# ---------- LIME (probabilities, eval mode, same preprocessing) ----------
def lime_map(model, img_u8, cls, n=int(os.environ.get("LIME_N", 600))):
    from lime import lime_image
    def fn(batch):
        with torch.no_grad():
            return torch.softmax(model(to_batch([Image.fromarray(b.astype(np.uint8)) for b in batch], cropped=True)), 1).cpu().numpy()
    seg = lambda im: slic(im, n_segments=40, compactness=12, sigma=1)
    exp = lime_image.LimeImageExplainer(random_state=0).explain_instance(
        img_u8, fn, labels=(cls,), num_samples=n, segmentation_fn=seg, batch_size=64)
    segs = exp.segments; m = np.zeros(segs.shape, np.float32)
    for sid, wgt in exp.local_exp[cls]: m[segs == sid] = wgt          # signed; keep positive evidence only
    return np.clip(m, 0, None)


# ---------- SHAP (partition explainer w/ blur masker; max_evals >> the 100 of the Phase I script) ----------
def shap_map(model, img_u8, cls, max_evals=int(os.environ.get("SHAP_EVALS", 500))):
    import shap
    def f(x):
        x = np.asarray(x, np.float32)
        ims = [Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)) for a in x]
        with torch.no_grad():
            return torch.softmax(model(to_batch(ims, cropped=True)), 1).cpu().numpy()
    masker = shap.maskers.Image("blur(32,32)", img_u8.shape)
    ex = shap.Explainer(f, masker, output_names=CLASSES)
    sv = ex(img_u8[None].astype(np.float32), max_evals=max_evals, batch_size=64, outputs=[cls])
    return np.clip(sv.values[0, ..., 0].sum(-1), 0, None)             # sum over RGB, positive evidence


def top_mask(m, q=.8): return m >= np.quantile(m, q)

def main(n_per_group=8):
    df = load_table(); model = load_model()
    pick = []
    for g, d in df.groupby("group"):
        k = n_per_group
        d = d.assign(a=(d.p_muffin - .5).abs())
        # borderline/wrong: most uncertain first; confident: random
        pick += list((d.sort_values("a") if g != "confident-correct" else d.sample(frac=1, random_state=0)).index[:k])
    maps, rows = {}, []
    for i in tqdm(pick):
        r = df.loc[i]
        im = crop_only(open_rgb(r.path)); u8 = np.asarray(im)
        x = norm224(im)[None].to(DEVICE); cls = int(r.pred)
        m = {"gradcam": to_grid(gradcam(model, x.clone().requires_grad_(True), cls)),
             "lime": to_grid(lime_map(model, u8, cls)),
             "shap": to_grid(shap_map(model, u8, cls))}
        maps[str(i)] = np.stack([m["gradcam"], m["lime"], m["shap"]])
        yy, xx = np.mgrid[:G, :G]; centre = (abs(yy - (G - 1) / 2) <= G / 4) & (abs(xx - (G - 1) / 2) <= G / 4)
        row = dict(idx=i, group=r.group, true_label=r.true_label, p_muffin=r.p_muffin)
        for k, v in m.items(): row[f"centre_mass_{k}"] = v[centre].sum() / (v.sum() + 1e-12)
        for a, b in [("gradcam", "lime"), ("gradcam", "shap"), ("lime", "shap")]:
            A, B = top_mask(m[a]), top_mask(m[b])
            row[f"iou_{a}_{b}"] = (A & B).sum() / max((A | B).sum(), 1)
            row[f"rho_{a}_{b}"] = spearmanr(m[a].ravel(), m[b].ravel())[0]
        rows.append(row)
    np.savez(f"{OUT}/expl_maps.npz", **maps)
    M = pd.DataFrame(rows); M.to_csv(f"{OUT}/expl_metrics.csv", index=False)

    sns.set_theme(style="whitegrid", context="talk", font_scale=.7)
    pal = {"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    cm = M.melt(id_vars="group", value_vars=[c for c in M if c.startswith("centre_mass")], var_name="method", value_name="v")
    cm["method"] = cm.method.str.replace("centre_mass_", "")
    sns.boxplot(data=cm, x="method", y="v", hue="group", palette=pal, ax=ax[0]); ax[0].set_title("Attribution mass in centre box"); ax[0].set_ylabel("share")
    io = M.melt(id_vars="group", value_vars=[c for c in M if c.startswith("iou_")], var_name="pair", value_name="v")
    io["pair"] = io.pair.str.replace("iou_", "").str.replace("_", "–")
    sns.boxplot(data=io, x="pair", y="v", hue="group", palette=pal, ax=ax[1], legend=False); ax[1].set_title("Top-20% region IoU between methods")
    rh = M.melt(id_vars="group", value_vars=[c for c in M if c.startswith("rho_")], var_name="pair", value_name="v")
    rh["pair"] = rh.pair.str.replace("rho_", "").str.replace("_", "–")
    sns.boxplot(data=rh, x="pair", y="v", hue="group", palette=pal, ax=ax[2], legend=False); ax[2].set_title("Spearman ρ between maps")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_expl_agreement.png", dpi=160); plt.close()

    # example panel: 2 per group
    ex = M.groupby("group").head(2)
    fig, axs = plt.subplots(len(ex), 4, figsize=(11, 2.7 * len(ex)))
    for row_i, (_, r) in enumerate(ex.iterrows()):
        im = crop_only(open_rgb(df.loc[r.idx].path)); mm = maps[str(int(r.idx))]
        axs[row_i, 0].imshow(im); axs[row_i, 0].set_title(f"{r.group}\n{r.true_label}  p(muffin)={r.p_muffin:.2f}", fontsize=8)
        for j, nm in enumerate(["Grad-CAM", "LIME", "SHAP"]):
            axs[row_i, j + 1].imshow(im); axs[row_i, j + 1].imshow(np.kron(mm[j], np.ones((16, 16))), cmap="jet", alpha=.5)
            axs[row_i, j + 1].set_title(nm, fontsize=8)
        for a in axs[row_i]: a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_expl_examples.png", dpi=150); plt.close()
    print(M.groupby("group").mean(numeric_only=True).round(3).T)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
