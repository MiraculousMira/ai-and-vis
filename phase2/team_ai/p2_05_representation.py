"""Step 5 - representation space: where does class separation emerge, and where do borderline images stay entangled?

(a) layer-wise separability: silhouette (cosine) + 5-fold linear-probe accuracy on GAP features of layer1..layer4
(b) kNN neighbourhood purity in the penultimate space, per group (needs p2_01 output)
(c) distance of each image to its own / other class centroid -> borderline images should sit between the centroids
Output: fig_layerwise.png, fig_knn_purity.png, repr_summary.txt
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import *

df = load_table(); y = df.y.values
L = np.load(f"{OUT}/emb_layers.npz"); P = np.load(f"{OUT}/emb_penultimate.npy")
feats = {f"layer{i}": L[f"layer{i}"] for i in range(1, 5)}
lines = []

# (a) layer-wise: use out-of-fold probe probabilities so we can also see WHICH groups the probe finds hard
res, oof = [], {}
for name, X in feats.items():
    sil = silhouette_score(X, y, metric="cosine")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=.1))
    pr = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    oof[name] = pr
    res.append(dict(layer=name, silhouette=sil, probe_acc=((pr > .5) == y).mean()))
    for g in df.group.unique():
        m = (df.group == g).values
        res[-1][f"probe_acc_{g}"] = ((pr[m] > .5) == y[m]).mean()
R = pd.DataFrame(res); lines.append(R.round(3).to_string(index=False)); print(lines[-1])

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(R.layer, R.silhouette, "o-"); ax[0].set_ylabel("silhouette (cosine, true class)"); ax[0].set_title("Class separation by depth")
for g, c in {"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"}.items():
    if f"probe_acc_{g}" in R: ax[1].plot(R.layer, R[f"probe_acc_{g}"], "o-", color=c, label=g)
ax[1].set_ylabel("linear-probe accuracy (5-fold)"); ax[1].set_title("Probe accuracy by group: where do hard images get resolved?"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_layerwise.png", dpi=160); plt.close()

# (b) kNN purity per group (neighbour impurity = share of the 10 nearest neighbours with the OTHER true class)
g = df.groupby("group").knn_other_class_frac.agg(["mean", "median", "count"]); lines.append("\nkNN impurity by group:\n" + g.round(3).to_string()); print(lines[-1])
d = df[df.borderline | ~df.correct]
lines.append(f"borderline/wrong images with >=1 other-class neighbour among 10: {(d.knn_other_class_frac > 0).mean():.2%}   "
             f"(confident-correct: {(df[df.group=='confident-correct'].knn_other_class_frac > 0).mean():.2%})")
print(lines[-1])

# (c) centroid geometry in the penultimate space
c0, c1 = P[y == 0].mean(0), P[y == 1].mean(0)
axis = (c1 - c0) / np.linalg.norm(c1 - c0)
df["proj"] = (P - (c0 + c1) / 2) @ axis                       # position along the class axis (0 = midpoint)
df["off_axis"] = np.linalg.norm((P - (c0 + c1) / 2) - np.outer(df.proj, axis), axis=1)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
pal = {"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"}
sns.scatterplot(data=df, x="proj", y="off_axis", hue="group", palette=pal, s=14, ax=ax[0]); ax[0].set_title("Position along class axis vs. distance off the axis")
sns.boxplot(data=df, x="group", y="knn_other_class_frac", palette=pal, ax=ax[1]); ax[1].set_title("kNN impurity (10-NN, penultimate)"); ax[1].tick_params(axis="x", rotation=15)
sns.scatterplot(data=df, x="umap_x", y="umap_y", hue="group", palette=pal, s=10, alpha=.7, ax=ax[2]); ax[2].set_title("UMAP of penultimate features")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_knn_purity.png", dpi=160); plt.close()
lines.append("\nclass-axis position by group:\n" + df.groupby("group")[["proj", "off_axis"]].mean().round(3).to_string()); print(lines[-1])
open(f"{OUT}/repr_summary.txt", "w").write("\n".join(lines))
