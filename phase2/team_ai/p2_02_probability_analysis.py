"""Step 2 - probability analysis (instructors' hint: look at probabilities, not only errors).

Figures -> $P2_OUT/fig_*.png ; numbers -> $P2_OUT/prob_summary.txt (quote these in the slides).
Works from model_eval_results.csv alone; metadata panels appear after p2_01_precompute.py was run.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from common import *

sns.set_theme(style="whitegrid", context="talk", font_scale=.7)
PAL = {"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"}
df = load_table()
lines = []
def say(s=""): print(s); lines.append(s)

# ---------- 1. where do errors live on the probability axis? ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
bins = np.linspace(0, 1, 41)
for c, col in [(0, "#8172B3"), (1, "#C44E52")]:
    d = df[df.y == c]
    ax[0].hist(d.p_muffin, bins=bins, alpha=.6, color=col, label=f"true {CLASSES[c]} (n={len(d)})")
ax[0].axvspan(*BAND, color="gold", alpha=.18, label=f"borderline band {BAND}")
ax[0].axvline(.5, color="k", ls="--", lw=1)
ax[0].set_yscale("log"); ax[0].set_xlabel("p(muffin)"); ax[0].set_ylabel("images (log)")
ax[0].set_title("Probability mass is pushed to 0/1; the tails are the story"); ax[0].legend(fontsize=8)

# signed margin toward the TRUE class: <0 = wrong, small positive = barely right
order = df.sort_values("p_true").reset_index(drop=True)
ax[1].scatter(order.index, order.p_true, c=order.group.map(PAL), s=10)
ax[1].axhline(.5, color="k", ls="--", lw=1)
ax[1].set_xlabel("test images ranked by p(true class)"); ax[1].set_ylabel("p(true class)")
ax[1].set_title("Ranked probability of the true class")
for g, c in PAL.items(): ax[1].scatter([], [], c=c, label=g)
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_prob_distribution.png", dpi=160); plt.close()

n, nb, nw = len(df), int(df.borderline.sum()), int((~df.correct).sum())
say(f"N={n}  errors={nw} ({nw/n:.2%})  borderline(p in {BAND})={nb} ({nb/n:.2%})")
say(f"errors inside band: {int(((~df.correct)&df.borderline).sum())}/{nw}   "
    f"max confidence among errors: {df.loc[~df.correct,'p_true'].rsub(1).max():.3f}")
say(f"borderline but CORRECT: {nb-int(((~df.correct)&df.borderline).sum())}  -> error counts alone hide these")
for lo, hi in [(.02, .98), (.05, .95), (.1, .9)]:
    m = df.p_muffin.between(lo, hi, inclusive="neither")
    say(f"  band ({lo},{hi}): {int(m.sum())} images, {int((m&~df.correct).sum())} errors")

# ---------- 2. is borderline-ness systematic? -> filename source id (img_<src>_<n>) ----------
if df.src.notna().any():
    t = df.groupby(["true_label", "src"]).agg(n=("y", "size"), borderline=("borderline", "mean"),
                                              err=("correct", lambda s: 1 - s.mean()),
                                              mean_p_true=("p_true", "mean")).reset_index()
    say("\nBorderline rate by true class x source id:\n" + t.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    sns.barplot(data=t, x="src", y="borderline", hue="true_label", ax=ax[0], palette=["#8172B3", "#C44E52"])
    ax[0].set_ylabel("share of images with p in band"); ax[0].set_xlabel("source id (img_<id>_*)")
    ax[0].set_title("Borderline rate by source id")
    sns.stripplot(data=df, x="src", y="margin", hue="true_label", dodge=True, size=3, alpha=.5, ax=ax[1],
                  palette=["#8172B3", "#C44E52"], legend=False)
    ax[1].axhline(0, color="k", ls="--", lw=1); ax[1].set_ylabel("logit margin (muffin - chihuahua)")
    ax[1].set_title("Logit margin per source id"); ax[1].set_xlabel("source id")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_source_breakdown.png", dpi=160); plt.close()
    for c in CLASSES:
        d = df[df.true_label == c]
        hi = d.src.isin([2, 4])
        tab = [[int((hi & d.borderline).sum()), int((hi & ~d.borderline).sum())],
               [int((~hi & d.borderline).sum()), int((~hi & ~d.borderline).sum())]]
        o, p = stats.fisher_exact(tab)
        say(f"Fisher exact, {c}: borderline in src{{2,4}} vs others  odds={o:.2f}  p={p:.2g}  table={tab}")

# ---------- 3. relate probability to Phase I metadata ----------
meta = [c for c in ["resolution", "min_side", "brightness", "contrast", "saturation", "red", "green", "blue",
                    "edge_density", "brown_frac"] if c in df.columns]
if meta:
    rows = []
    for c in meta:
        for cls in CLASSES:
            d = df[df.true_label == cls]
            rho, p = stats.spearmanr(d[c], d.p_true)
            rows.append(dict(feature=c, cls=cls, rho=rho, p=p))
    R = pd.DataFrame(rows)
    say("\nSpearman(feature, p(true class)) per class:\n" + R.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    sns.heatmap(R.pivot(index="feature", columns="cls", values="rho"), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax[0]); ax[0].set_title("Spearman rho: feature vs p(true class)")
    d = df.assign(res_q=pd.qcut(df.min_side, 6, duplicates="drop"))
    g = d.groupby(["res_q", "true_label"], observed=True).agg(bord=("borderline", "mean"), n=("y", "size")).reset_index()
    g["res_q"] = g.res_q.astype(str)
    sns.barplot(data=g, x="res_q", y="bord", hue="true_label", ax=ax[1], palette=["#8172B3", "#C44E52"])
    ax[1].set_xlabel("shorter image side (px), quantile bins"); ax[1].set_ylabel("borderline share")
    ax[1].tick_params(axis="x", rotation=30); ax[1].set_title("Borderline rate vs. native resolution")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_metadata_vs_prob.png", dpi=160); plt.close()

    # low-resolution gallery: correct vs incorrect (feedback request)
    low = df[df.min_side <= df.min_side.quantile(.25)]
    pick = pd.concat([low[low.correct].sort_values("p_true").head(6),      # barely-correct low-res
                      low[low.correct].sort_values("p_true").tail(3),      # very confident low-res
                      low[~low.correct].head(6)])                          # wrong low-res
    fig, axs = plt.subplots(3, 5, figsize=(14, 9)); axs = axs.ravel()
    for a, (_, r) in zip(axs, pick.head(15).iterrows()):
        a.imshow(open_rgb(r.path)); a.axis("off")
        a.set_title(f"{r.true_label} | {'OK' if r.correct else 'WRONG'}\np(muffin)={r.p_muffin:.2f}  {int(r.width)}x{int(r.height)}", fontsize=8,
                    color="#D1495B" if not r.correct else "k")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_lowres_gallery.png", dpi=150); plt.close()

# ---------- 4. gallery of the most borderline images ----------
if os.path.exists(df.path.iloc[0]):
    top = df.assign(a=(df.p_muffin - .5).abs()).sort_values("a").head(15)
    fig, axs = plt.subplots(3, 5, figsize=(14, 9)); axs = axs.ravel()
    for a, (_, r) in zip(axs, top.iterrows()):
        a.imshow(open_rgb(r.path)); a.axis("off")
        a.set_title(f"{r.true_label} | p(muffin)={r.p_muffin:.2f} | {r.fname}", fontsize=8,
                    color="#D1495B" if not r.correct else "k")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_most_borderline.png", dpi=150); plt.close()

open(f"{OUT}/prob_summary.txt", "w").write("\n".join(lines))
