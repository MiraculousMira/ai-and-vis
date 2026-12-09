"""Streamlit dashboard: borderline-probability explorer for the muffin-vs-chihuahua ResNet-50.
Run:  streamlit run dashboard.py      (after p2_01_precompute.py; p2_04 output is optional)
"""
import os, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from common import *

st.set_page_config(page_title="Muffin vs Chihuahua - borderline explorer", layout="wide")
GCOL = {"confident-correct": "#4C78A8", "borderline-correct": "#F2B134", "wrong": "#D1495B"}

def sync_inspector_selection():
    st.session_state["sel"] = st.session_state["inspector_image"]


def sync_whatif_selection():
    st.session_state["sel"] = st.session_state["whatif_image"]


@st.cache_data
def load():
    df = load_table().copy()
    df["idx"] = df.index
    return df
@st.cache_resource
def get_model(): return load_model()
@st.cache_data
def load_maps():
    f = f"{OUT}/expl_maps.npz"
    return dict(np.load(f)) if os.path.exists(f) else {}

df, maps = load(), load_maps()
has_meta = "brightness" in df.columns and "umap_x" in df.columns

# ---------------- sidebar filters ----------------
sb = st.sidebar; sb.header("Filters")
cls = sb.multiselect("True class", CLASSES, CLASSES)
grp = sb.multiselect("Group", list(GCOL), list(GCOL))
prange = sb.slider("p(muffin)", 0.0, 1.0, (0.0, 1.0), 0.01)
f = df.true_label.isin(cls) & df.group.isin(grp) & df.p_muffin.between(*prange)
if "src" in df and df.src.notna().any():
    src = sb.multiselect("Source id (img_<id>_*)", sorted(df.src.dropna().unique()), sorted(df.src.dropna().unique())); f &= df.src.isin(src)
if has_meta:
    lo, hi = float(df.min_side.min()), float(df.min_side.max())
    ms = sb.slider("Shorter image side (px)", lo, hi, (lo, hi)); f &= df.min_side.between(*ms)
    br = sb.slider("Brightness", 0.0, 1.0, (0.0, 1.0)); f &= df.brightness.between(*br)
d = df[f]
sb.metric("Images selected", f"{len(d)} / {len(df)}"); sb.metric("Errors in selection", int((~d.correct).sum()))

st.title("Where does the model hesitate?")
st.caption("ResNet-50, head-only fine-tune, 3 epochs. Colour = group defined from p(muffin): "
           f"borderline = {BAND[0]} < p < {BAND[1]}, wrong = misclassified.")
tab_over, tab_insp, tab_whatif, tab_ins = st.tabs(["Overview", "Image inspector", "What-if", "Insights"])

# ---------------- overview ----------------
with tab_over:
    c1, c2 = st.columns([3, 2])
    colour = c1.radio("Colour UMAP by", ["p_muffin", "group", "correct", "min_side", "brightness", "src"] if has_meta else ["p_muffin", "group"], horizontal=True)
    if has_meta:
        kw = dict(color_discrete_map=GCOL) if colour == "group" else (dict(color_continuous_scale="RdBu_r", range_color=(0, 1)) if colour == "p_muffin" else {})
        dd = d.assign(correct=d.correct.astype(str), src=d.src.astype(str))
        fig = px.scatter(dd, x="umap_x", y="umap_y", color=colour, custom_data=["idx"], hover_data=["fname", "p_muffin", "true_label"], **kw)
        fig.update_traces(marker=dict(size=7, opacity=.75)); fig.update_layout(height=520, title="UMAP of penultimate features (click / lasso to select)")
        sel = c1.plotly_chart(fig, on_select="rerun", key="umap", selection_mode=("points", "lasso", "box"))
        picked = [int(p["customdata"][0]) for p in (sel.selection.points if sel and sel.selection else [])]
        if picked:
            st.session_state["picked"] = picked
            st.session_state["sel"] = picked[0]
    else:
        c1.info("Run p2_01_precompute.py to get UMAP coordinates and metadata.")
    h = px.histogram(d, x="p_muffin", color="group", nbins=40, color_discrete_map=GCOL, log_y=True, title="p(muffin) distribution (log count)")
    h.add_vrect(x0=BAND[0], x1=BAND[1], fillcolor="gold", opacity=.12, line_width=0); h.update_layout(height=520)
    c2.plotly_chart(h, width="stretch")
    pk = st.session_state.get("picked")
    if pk:
        sub = df.loc[pk]; st.subheader(f"Selected {len(sub)} points")
        m1, m2, m3 = st.columns(3); m1.metric("errors", int((~sub.correct).sum())); m2.metric("borderline", int(sub.borderline.sum()))
        m3.metric("mean kNN impurity", f"{sub.knn_other_class_frac.mean():.2f}" if "knn_other_class_frac" in sub else "n/a")
        st.dataframe(sub[["fname", "true_label", "p_muffin", "group"] + (["min_side", "brightness"] if has_meta else [])].sort_values("p_muffin"), height=220)

# ---------------- inspector ----------------
with tab_insp:
    cand = d.assign(u=(d.p_muffin - .5).abs()).sort_values("u")
    opts = list(cand.idx)
    if not opts:
        st.warning("No image matches the filters.")
        st.stop()

    selected = st.session_state.get("sel", st.session_state.get("picked", [opts[0]])[0])
    if selected not in opts:
        selected = opts[0]

    # Set the widget state before constructing the widget, so switching tabs
    # restores the canonical shared selection instead of resetting it.
    st.session_state["inspector_image"] = selected

    i = st.selectbox(
        "Image (sorted by uncertainty)",
        opts,
        index=opts.index(selected),
        key="inspector_image",
        on_change=sync_inspector_selection,
        format_func=lambda k: f"{df.loc[k,'fname']}  |  {df.loc[k,'true_label']}  |  p(muffin)={df.loc[k,'p_muffin']:.3f}  |  {df.loc[k,'group']}"
    )
    r = df.loc[i]
    st.session_state["sel"] = i
    cols = st.columns([1, 1, 1, 1, 1])
    if os.path.exists(r.path):
        im = open_rgb(r.path); cols[0].image(im, caption=f"{r.true_label} (true)  {im.size[0]}x{im.size[1]}")
        for j, nm in enumerate(["Grad-CAM", "LIME", "SHAP"]):
            if str(i) in maps:
                a = crop_only(im); m = np.kron(maps[str(i)][j], np.ones((16, 16)))
                fig = go.Figure(go.Image(z=np.asarray(a))); fig.add_trace(go.Heatmap(z=m[::-1][::-1], colorscale="Jet", opacity=.5, showscale=False))
                fig.update_yaxes(autorange="reversed"); fig.update_layout(margin=dict(l=0, r=0, t=25, b=0), title=nm, height=260, xaxis_visible=False, yaxis_visible=False)
                cols[j + 1].plotly_chart(fig, width="stretch")
            else: cols[j + 1].caption(f"{nm}: not precomputed for this image (p2_04 covers a stratified sample)")
        bar = go.Figure(go.Bar(x=[1 - r.p_muffin, r.p_muffin], y=["chihuahua", "muffin"], orientation="h", marker_color=["#8172B3", "#C44E52"]))
        bar.update_layout(height=200, xaxis_range=[0, 1], margin=dict(l=0, r=0, t=25, b=0), title=f"logit margin = {r.margin:+.2f}")
        cols[4].plotly_chart(bar, width="stretch")
        if "knn_ids" in r:
            st.markdown("**5 nearest neighbours in penultimate space**")
            nc = st.columns(5)
            for c, k in zip(nc, list(r.knn_ids)[:5]):
                n = df.loc[k]; c.image(open_rgb(n.path).resize((160, 160)), caption=f"{n.true_label}  p={n.p_muffin:.2f}")
    else: st.error(f"Image not found: {r.path}  (set DATA_ROOT)")

# ---------------- what-if ----------------
with tab_whatif:
    if d.empty:
        st.warning("No image matches the filters.")
    else:
        whatif_opts = d.assign(u=(d.p_muffin - .5).abs()).sort_values("u").idx.tolist()
        selected = st.session_state.get("sel", whatif_opts[0])
        if selected not in whatif_opts:
            selected = whatif_opts[0]

        # Synchronize this widget with the canonical selection before it is
        # instantiated, then report future changes through its callback.
        st.session_state["whatif_image"] = selected

        k = st.selectbox(
            "Image (sorted by uncertainty)",
            whatif_opts,
            index=whatif_opts.index(selected),
            key="whatif_image",
            on_change=sync_whatif_selection,
            format_func=lambda index: (
                f"{df.loc[index, 'fname']}  |  {df.loc[index, 'true_label']}  |  "
                f"p(muffin)={df.loc[index, 'p_muffin']:.3f}  |  {df.loc[index, 'group']}"
            ),
        )
        r = df.loc[k]
        st.session_state["sel"] = k
        st.write(f"Selected: **{r.fname}** ({r.true_label}); baseline p(muffin) = {r.p_muffin:.3f}")
        c = st.columns(5)
        g_ = c[0].checkbox("Grayscale"); bl = c[1].slider("Blur radius", 0.0, 10.0, 0.0, .5)
        br_ = c[2].slider("Brightness x", .3, 1.8, 1.0, .05); rs = c[3].slider("Downscale to (px)", 16, 224, 224, 8)
        sh = c[4].checkbox("Shuffle 4x4 patches")
        if os.path.exists(r.path):
            base = crop_only(open_rgb(r.path)); x = base
            if g_: x = ImageOps.grayscale(x).convert("RGB")
            if bl: x = x.filter(ImageFilter.GaussianBlur(bl))
            x = ImageEnhance.Brightness(x).enhance(br_)
            if rs < 224: x = x.resize((rs, rs), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
            if sh:
                a = np.asarray(x); t = 56; tiles = [a[i*t:(i+1)*t, j*t:(j+1)*t] for i in range(4) for j in range(4)]
                perm = np.random.default_rng(0).permutation(16); out = a.copy()
                for q, s_ in enumerate(perm): i_, j_ = divmod(q, 4); out[i_*t:(i_+1)*t, j_*t:(j_+1)*t] = tiles[s_]
                x = Image.fromarray(out)
            p0, p1 = predict_pils(get_model(), [base, x], cropped=True)
            a, b, c3 = st.columns(3); a.image(base, caption=f"original  p(muffin)={p0:.3f}"); b.image(x, caption=f"perturbed  p(muffin)={p1:.3f}")
            c3.metric("p(muffin)", f"{p1:.3f}", f"{p1 - p0:+.3f}"); c3.metric("prediction", CLASSES[int(p1 >= .5)], "flipped" if (p1 >= .5) != (p0 >= .5) else "unchanged")
        else: st.error(f"Image not found: {r.path}  (set DATA_ROOT)")

# ---------------- insights (numbers computed live; edit the interpretation text after you have looked at the figures) ----------------
with tab_ins:
    nb, nw = int(df.borderline.sum()), int((~df.correct).sum())
    st.markdown(f"**1. Errors are borderline cases.** {int(((~df.correct)&df.borderline).sum())} of {nw} errors lie in the band; "
                f"the most confident error has confidence in its wrong class = {df.loc[~df.correct,'p_true'].rsub(1).max():.2f}. "
                f"But {nb - int(((~df.correct)&df.borderline).sum())} borderline images are classified *correctly* - invisible in an error list.")
    if "src" in df and df.src.notna().any():
        t = df.groupby(["true_label", "src"]).borderline.mean().unstack(0).round(3)
        st.markdown("**2. Borderline rate by source id** (share of images with p in band)"); st.dataframe(t.T)
    if "knn_other_class_frac" in df:
        st.markdown("**3. Neighbourhoods are mixed for borderline images?**")
        st.dataframe(df.groupby("group").knn_other_class_frac.agg(["mean", "count"]).round(3))
    for f_, cap in [("fig_perturbations.png", "Counterfactual perturbations"), ("fig_expl_agreement.png", "Method agreement"),
                    ("fig_layerwise.png", "Layer-wise separability"), ("fig_training_dynamics.png", "Training dynamics")]:
        if os.path.exists(f"{OUT}/{f_}"): st.image(f"{OUT}/{f_}", caption=cap)
    st.text_area("Your interpretation (write after checking the figures)", "", height=140)
