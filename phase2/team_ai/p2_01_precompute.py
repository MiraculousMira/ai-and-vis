"""Step 1 - precompute everything once (probabilities, metadata, embeddings, UMAP, kNN).

Run:  python p2_01_precompute.py
Writes (in $P2_OUT, default phase2_out/):
  per_image.parquet   one row per test image (probabilities, metadata, groups, UMAP, kNN ids)
  emb_penultimate.npy (N, 2048)   avgpool features feeding the fc layer
  emb_layers.npz      layer1..layer4 global-avg-pooled features (for the layer-wise analysis)
"""
import numpy as np, pandas as pd, torch
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from common import *


def image_metadata(im):
    w, h = im.size
    a = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()
    gray = a.mean(2)
    gy, gx = np.gradient(gray)
    # "brown-ness": warm hue (R>G>B) with moderate saturation -> proxy for the colour hypothesis
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    brown = ((r > g) & (g > b) & (mx - mn > 0.1)).mean()
    return dict(width=w, height=h, resolution=w * h, min_side=min(w, h),
                brightness=gray.mean(), contrast=gray.std(), saturation=sat,
                red=r.mean(), green=g.mean(), blue=b.mean(),
                edge_density=np.hypot(gx, gy).mean(), brown_frac=brown)


def main():
    df = load_eval_df()
    model = load_model()
    store = {}
    hooks = [getattr(model, f"layer{i}").register_forward_hook(
        lambda m, i_, o, n=i: store.__setitem__(n, o.mean((2, 3)).detach().cpu()))
        for i in range(1, 5)]

    logits, penult, layers, meta = [], [], {i: [] for i in range(1, 5)}, []
    fc_in = {}
    model.avgpool.register_forward_hook(lambda m, i_, o: fc_in.__setitem__("x", o.flatten(1).detach().cpu()))

    B = 32
    for s in tqdm(range(0, len(df), B), desc="inference"):
        ims = [open_rgb(p) for p in df.path.iloc[s:s + B]]
        meta += [image_metadata(im) for im in ims]
        with torch.no_grad():
            lg = model(to_batch(ims))
        logits.append(lg.cpu().numpy()); penult.append(fc_in["x"].numpy())
        for i in range(1, 5): layers[i].append(store[i].numpy())
    for h in hooks: h.remove()

    logits = np.concatenate(logits); penult = np.concatenate(penult)
    p = torch.softmax(torch.tensor(logits), 1).numpy()
    df["logit_chi"], df["logit_muf"] = logits[:, 0], logits[:, 1]
    df["margin"] = logits[:, 1] - logits[:, 0]            # >0 -> muffin. Preferred over p near 0/1 (no saturation)
    df["p_muffin"] = p[:, 1]
    df["pred"] = (df.p_muffin >= .5).astype(int)
    df["correct"] = df.pred == df.y
    df["p_true"] = np.where(df.y == 1, df.p_muffin, 1 - df.p_muffin)   # prob. of the TRUE class
    df["group"] = group_of(df.p_muffin.values, df.y.values)
    df["borderline"] = (df.p_muffin > BAND[0]) & (df.p_muffin < BAND[1])
    df = pd.concat([df, pd.DataFrame(meta)], axis=1)
    df["res_bin"] = pd.qcut(df.resolution, 4, labels=["lowest", "low", "high", "highest"], duplicates="drop")

    # sanity check against Phase I CSV (they must agree, otherwise wrong model/preprocessing)
    agree = (df.pred == (df.predicted_label == "muffin").astype(int)).mean()
    print(f"agreement with model_eval_results.csv predictions: {agree:.4f}")
    print(f"max |confidence diff| vs CSV: {np.abs(np.maximum(df.p_muffin, 1-df.p_muffin) - df.confidence).max():.2e}")

    # ---- embedding, kNN ----
    np.save(f"{OUT}/emb_penultimate.npy", penult)
    np.savez(f"{OUT}/emb_layers.npz", **{f"layer{i}": np.concatenate(layers[i]) for i in range(1, 5)})
    K = 10
    nn_ = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(penult)
    dist, idx = nn_.kneighbors(penult)
    idx, dist = idx[:, 1:], dist[:, 1:]
    df["knn_ids"] = [list(map(int, r)) for r in idx]
    df["knn_cos_dist_mean"] = dist.mean(1)
    df["knn_other_class_frac"] = (df.y.values[idx] != df.y.values[:, None]).mean(1)   # neighbour impurity (true labels)
    try:
        import umap
        xy = umap.UMAP(n_neighbors=15, min_dist=.1, metric="cosine", random_state=42).fit_transform(penult)
    except ImportError:
        from sklearn.decomposition import PCA
        print("umap-learn not installed -> falling back to PCA (pip install umap-learn)")
        xy = PCA(2, random_state=42).fit_transform(penult)
    df["umap_x"], df["umap_y"] = xy[:, 0], xy[:, 1]

    df = df.drop(columns=["filepath"])
    try:
        df.to_parquet(f"{OUT}/per_image.parquet")
    except Exception as e:
        print("parquet failed (pip install pyarrow) ->", e); df.to_pickle(f"{OUT}/per_image.pkl")
    print(df.groupby("group").size())
    return df


if __name__ == "__main__":
    main()
