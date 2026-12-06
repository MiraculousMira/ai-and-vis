"""
ResNet-50 Latent Space & Diagnostic Explorer (real data version)

Uses the artifacts of the training/eval script:
  - model_eval_results.csv            (filepath, true_label, predicted_label, confidence, is_correct)
  - resnet50_muffin_chihuahua.pth     (fine-tuned ResNet-50 weights)

Pipeline (run once, then cached in latent_cache.npz):
  1. Load every test image listed in the CSV.
  2. Run it through the fine-tuned ResNet-50 and capture the 2048-d penultimate features
     (the input of the final fc layer), the softmax entropy and the feature L2 norm.
  3. Reduce the features to 2D with cosine UMAP.

Run this from the same directory as the eval script so the relative filepaths in the CSV resolve.
Delete latent_cache.npz if you retrain the model or change the CSV.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

import umap
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output

# --- Configuration -----------------------------------------------------------
CSV_PATH = "model_eval_results.csv"
WEIGHTS_PATH = "resnet50_muffin_chihuahua.pth"
CACHE_PATH = "latent_cache.npz"
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CD_COLS = ["sample_id", "true_label", "pred_label", "confidence", "entropy", "feature_norm", "filename"]


# -----------------------------------------------------------------------------
# 1. FEATURE EXTRACTION (real model, real images)
# -----------------------------------------------------------------------------
class PathDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def extract_features(filepaths, class_names):
    """Returns (features [N, 2048], entropy [N] in 0..1, l2 norm [N])."""
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"Weights not found: {WEIGHTS_PATH}")

    # Same preprocessing as the eval script's test_transform
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model.to(DEVICE).eval()

    # Split off the classifier head so the backbone outputs the penultimate features
    head = model.fc
    model.fc = nn.Identity()

    loader = DataLoader(PathDataset(filepaths, transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    feats, entropies = [], []
    log_k = np.log(len(class_names))
    with torch.no_grad():
        for x in tqdm(loader, desc="Extracting features"):
            f = model(x.to(DEVICE))
            p = torch.softmax(head(f), dim=1)
            ent = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1) / log_k  # normalized to [0, 1]
            feats.append(f.cpu().numpy())
            entropies.append(ent.cpu().numpy())

    feats = np.concatenate(feats).astype(np.float32)
    entropies = np.concatenate(entropies).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1).astype(np.float32)
    return feats, entropies, norms


def load_dataset():
    df = pd.read_csv(CSV_PATH)
    missing = [p for p in df["filepath"] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) from the CSV were not found (first: {missing[0]}). "
            "Run from the directory the eval script was run in."
        )

    class_names = sorted(set(df["true_label"]) | set(df["predicted_label"]))
    paths = df["filepath"].to_numpy().astype(str)

    cache_ok = False
    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH)
        cache_ok = np.array_equal(cache["filepaths"], paths)
        if cache_ok:
            print(f"[+] Using cached features/UMAP from {CACHE_PATH}")
            coords, entropies, norms = cache["coords"], cache["entropy"], cache["norm"]

    if not cache_ok:
        print(f"[+] Extracting ResNet-50 features for {len(df)} images on {DEVICE}...")
        feats, entropies, norms = extract_features(paths, class_names)
        print("[+] Running cosine UMAP...")
        coords = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(feats)
        np.savez(CACHE_PATH, filepaths=paths, coords=coords, entropy=entropies, norm=norms)

    out = pd.DataFrame({
        "sample_id": [f"IMG_{i:04d}" for i in range(len(df))],
        "filename": [os.path.basename(p) for p in paths],
        "umap_x": coords[:, 0],
        "umap_y": coords[:, 1],
        "true_label": df["true_label"].values,
        "pred_label": df["predicted_label"].values,
        "confidence": df["confidence"].values,
        "feature_norm": norms,
        "entropy": entropies,
        "is_error": ~df["is_correct"].astype(bool).values,
    })
    out["status"] = out.apply(
        lambda r: f"Correct, {r['true_label']}" if not r["is_error"] else f"Error, {r['pred_label']}",
        axis=1,
    )
    return out, class_names


# -----------------------------------------------------------------------------
# 2. PLOTLY VISUALIZATION ENGINE
# -----------------------------------------------------------------------------
CORRECT_COLORS = ["rgba(99, 149, 219, 0.5)", "rgba(45, 170, 160, 0.5)", "rgba(155, 120, 210, 0.5)", "rgba(120, 120, 120, 0.5)"]
ERROR_COLORS = ["rgba(235, 87, 87, 0.95)", "rgba(242, 153, 74, 0.95)", "rgba(200, 60, 160, 0.95)", "rgba(60, 60, 60, 0.95)"]
ERROR_SYMBOLS = ["triangle-up", "diamond", "square", "x"]


def build_latent_space_figure(df, class_names):
    fig = go.Figure()

    if len(df) > 10:
        fig.add_trace(go.Histogram2dContour(
            x=df["umap_x"], y=df["umap_y"],
            colorscale=[[0, "rgba(241,245,249,0)"], [1, "rgba(203,213,225,0.25)"]],
            showscale=False, hoverinfo="skip", contours=dict(coloring="fill"),
        ))

    for i, cls in enumerate(class_names):
        name = f"Correct, {cls}"
        sub = df[df["status"] == name]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["umap_x"], y=sub["umap_y"], mode="markers", name=name,
            customdata=sub[CD_COLS].values.tolist(),
            marker=dict(size=8, color=CORRECT_COLORS[i % 4], symbol="circle",
                        line=dict(width=0.5, color="rgba(255, 255, 255, 0.6)")),
            hovertemplate="<b>%{customdata[0]}</b><br>True: %{customdata[1]}<br>Pred: %{customdata[2]} (%{customdata[3]:.1%})<extra></extra>",
        ))

    for i, cls in enumerate(class_names):
        name = f"Error, {cls}"
        sub = df[df["status"] == name]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["umap_x"], y=sub["umap_y"], mode="markers", name=name,
            customdata=sub[CD_COLS].values.tolist(),
            marker=dict(size=12, color=ERROR_COLORS[i % 4], symbol=ERROR_SYMBOLS[i % 4],
                        line=dict(width=1.5, color="#1A1A1A")),
            hovertemplate="<b>⚠️ MISCLASSIFICATION: %{customdata[0]}</b><br>True: %{customdata[1]}<br>Pred: <b>%{customdata[2]}</b> (%{customdata[3]:.1%})<extra></extra>",
        ))

    fig.update_layout(
        title=dict(
            text="<b>ResNet-50 Latent Manifold Explorer</b><br><span style='font-size: 13px; color: #666666;'>Cosine UMAP of penultimate-layer features | Use Lasso tool to dynamically adapt Confusion Matrix & Diagnostics</span>",
            font=dict(family="Inter, sans-serif", size=18, color="#1E293B"), x=0.02, y=0.96,
        ),
        xaxis=dict(title="UMAP Dimension 1", gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", showline=True),
        yaxis=dict(title="UMAP Dimension 2", gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", showline=True),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        legend=dict(title=dict(text="<b>Evaluation Status</b>"), bgcolor="rgba(255, 255, 255, 0.9)",
                    bordercolor="#E2E8F0", borderwidth=1, x=0.99, y=0.99, xanchor="right", yanchor="top"),
        margin=dict(l=60, r=30, t=80, b=60),
        height=660,
        dragmode="lasso",
    )
    return fig


def build_adaptive_confusion_matrix(df_subset, class_names, subtitle_text="Selected Subset"):
    k = len(class_names)
    matrix = np.zeros((k, k), dtype=int)
    for i, true_l in enumerate(class_names):
        for j, pred_l in enumerate(class_names):
            matrix[i, j] = len(df_subset[(df_subset["true_label"] == true_l) & (df_subset["pred_label"] == pred_l)])

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=[f"Pred: {c}" for c in class_names],
        y=[f"True: {c}" for c in class_names],
        colorscale="Blues", text=matrix, texttemplate="%{text}",
        textfont={"size": 16, "family": "Inter, sans-serif"}, showscale=False,
    ))
    fig.update_layout(
        title=dict(
            text=f"<b>Adaptive Confusion Matrix</b><br><span style='font-size: 11px; color: #64748B;'>{subtitle_text} (N={len(df_subset)})</span>",
            font=dict(size=13, color="#0F172A"),
        ),
        margin=dict(l=40, r=20, t=50, b=35), height=220,
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
    )
    return fig


# -----------------------------------------------------------------------------
# 3. DASH APPLICATION
# -----------------------------------------------------------------------------
def build_app(df, class_names):
    app = dash.Dash(__name__, external_stylesheets=["https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"])

    acc = (~df["is_error"]).mean() * 100
    err_count = int(df["is_error"].sum())
    mean_conf = df["confidence"].mean() * 100
    conf_min = float(np.floor(df["confidence"].min() * 20) / 20)  # slider starts at the lowest real confidence

    def metric_card(label, comp_id, value, color):
        return html.Div(style={"backgroundColor": "#FFFFFF", "padding": "10px 18px", "borderRadius": "10px", "border": "1px solid #E2E8F0", "textAlign": "center"}, children=[
            html.Div(label, style={"fontSize": "11px", "color": "#64748B", "fontWeight": "600", "textTransform": "uppercase"}),
            html.Div(id=comp_id, children=value, style={"fontSize": "18px", "fontWeight": "700", "color": color}),
        ])

    empty_hint = html.P("Click any point in the latent space to inspect its sample ID, softmax confidence, entropy uncertainty, and feature vector norms.", style={"fontSize": "13px", "color": "#64748B"})
    slider_marks = {round(v, 2): f"{int(round(v * 100))}%" for v in np.arange(conf_min, 1.0001, 0.1)}

    app.layout = html.Div(style={"fontFamily": "'Inter', sans-serif", "backgroundColor": "#F8FAFC", "minHeight": "100vh", "padding": "24px"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "20px"}, children=[
            html.Div(children=[
                html.H1("ResNet-50 Latent Space & Diagnostic Explorer", style={"fontSize": "24px", "fontWeight": "700", "color": "#0F172A", "margin": "0 0 4px 0"}),
                html.P(f"{len(df)} real test samples | classes: {', '.join(class_names)}", style={"fontSize": "14px", "color": "#64748B", "margin": "0"}),
            ]),
            html.Div(style={"display": "flex", "gap": "12px"}, children=[
                metric_card("Accuracy", "metric-acc", f"{acc:.1f}%", "#16A34A"),
                metric_card("Errors", "metric-errors", f"{err_count}", "#DC2626"),
                metric_card("Mean Conf.", "metric-conf", f"{mean_conf:.1f}%", "#0284C7"),
            ]),
        ]),

        html.Div(style={"display": "flex", "gap": "20px", "marginBottom": "20px"}, children=[
            html.Div(style={"flex": "2", "backgroundColor": "#FFFFFF", "padding": "16px 20px", "borderRadius": "12px", "border": "1px solid #E2E8F0", "display": "flex", "alignItems": "center", "gap": "24px"}, children=[
                html.Div(style={"flex": "1"}, children=[
                    html.Label("Filter View Category", style={"fontSize": "12px", "fontWeight": "600", "color": "#334155", "display": "block", "marginBottom": "6px"}),
                    dcc.Dropdown(
                        id="category-filter",
                        options=[{"label": "All Samples", "value": "ALL"}, {"label": "Misclassifications Only", "value": "ERRORS"}, {"label": "Correct Predictions Only", "value": "CORRECT"}],
                        value="ALL", clearable=False, style={"fontSize": "13px"},
                    ),
                ]),
                html.Div(style={"flex": "1.5"}, children=[
                    html.Label("Min Softmax Confidence Threshold", style={"fontSize": "12px", "fontWeight": "600", "color": "#334155", "display": "block", "marginBottom": "6px"}),
                    dcc.Slider(id="confidence-slider", min=conf_min, max=1.0, step=0.01, value=conf_min, marks=slider_marks),
                ]),
            ]),
            html.Div(style={"flex": "1", "backgroundColor": "#FFFFFF", "borderRadius": "12px", "border": "1px solid #E2E8F0", "padding": "8px 16px"}, children=[
                dcc.Graph(id="confusion-matrix-plot", figure=build_adaptive_confusion_matrix(df, class_names, "Active Dataset"), config={"displayModeBar": False}),
            ]),
        ]),

        html.Div(style={"display": "flex", "gap": "20px", "alignItems": "start"}, children=[
            html.Div(style={"flex": "2.5", "backgroundColor": "#FFFFFF", "borderRadius": "12px", "padding": "16px", "border": "1px solid #E2E8F0"}, children=[
                dcc.Graph(id="latent-scatter", figure=build_latent_space_figure(df, class_names), config={"displayModeBar": True, "scrollZoom": True}),
            ]),
            html.Div(style={"flex": "1", "backgroundColor": "#FFFFFF", "borderRadius": "12px", "padding": "20px", "border": "1px solid #E2E8F0", "minWidth": "360px"}, children=[
                html.H3("Sample Feature Diagnostics", style={"fontSize": "16px", "fontWeight": "600", "color": "#0F172A", "marginTop": "0"}),
                html.Hr(style={"border": "none", "borderTop": "1px solid #E2E8F0", "margin": "12px 0"}),
                html.Div(id="inspection-content", children=[empty_hint]),
            ]),
        ]),
    ])

    def apply_filters(cat_filter, min_conf):
        out = df[df["confidence"] >= min_conf]
        if cat_filter == "ERRORS":
            out = out[out["is_error"]]
        elif cat_filter == "CORRECT":
            out = out[~out["is_error"]]
        return out

    @app.callback(
        Output("latent-scatter", "figure"),
        [Input("category-filter", "value"), Input("confidence-slider", "value")],
    )
    def update_scatter_plot(cat_filter, min_conf):
        return build_latent_space_figure(apply_filters(cat_filter, min_conf), class_names)

    @app.callback(
        [Output("confusion-matrix-plot", "figure"),
         Output("metric-acc", "children"),
         Output("metric-errors", "children"),
         Output("metric-conf", "children"),
         Output("inspection-content", "children")],
        [Input("latent-scatter", "hoverData"),
         Input("latent-scatter", "clickData"),
         Input("latent-scatter", "selectedData"),
         Input("category-filter", "value"),
         Input("confidence-slider", "value")],
    )
    def update_analytics_and_inspector(hover_data, click_data, selected_data, cat_filter, min_conf):
        filtered_df = apply_filters(cat_filter, min_conf)

        selected_ids = []
        if selected_data and selected_data.get("points"):
            selected_ids = [p["customdata"][0] for p in selected_data["points"] if "customdata" in p]
        has_selection = len(selected_ids) > 0

        matrix_df, subtitle = filtered_df, "Active Filter Subset"
        if has_selection:
            matrix_df = filtered_df[filtered_df["sample_id"].isin(selected_ids)]
            subtitle = "Lasso Selected Region"

        if not matrix_df.empty:
            sub_acc = f"{(~matrix_df['is_error']).mean() * 100:.1f}%"
            sub_errs = f"{int(matrix_df['is_error'].sum())}"
            sub_conf = f"{matrix_df['confidence'].mean() * 100:.1f}%"
        else:
            sub_acc, sub_errs, sub_conf = "0.0%", "0", "0.0%"

        cm_fig = build_adaptive_confusion_matrix(matrix_df, class_names, subtitle)
        inspector = empty_hint

        if has_selection and len(selected_ids) > 1:
            sel_df = df[df["sample_id"].isin(selected_ids)]
            inspector = html.Div(children=[
                html.Div(style={"backgroundColor": "#F1F5F9", "padding": "14px", "borderRadius": "8px", "marginBottom": "16px"}, children=[
                    html.H4("📐 Lasso Regional Analytics", style={"fontSize": "14px", "fontWeight": "600", "color": "#0F172A", "margin": "0 0 8px 0"}),
                    html.Div(f"Selected Samples: {len(sel_df)}", style={"fontSize": "13px", "color": "#334155"}),
                    html.Div(f"Region Accuracy: {(~sel_df['is_error']).mean() * 100:.1f}%", style={"fontSize": "13px", "color": "#16A34A", "fontWeight": "600"}),
                    html.Div(f"Region Errors: {int(sel_df['is_error'].sum())}", style={"fontSize": "13px", "color": "#DC2626", "fontWeight": "600"}),
                    html.Div(f"Mean Confidence: {sel_df['confidence'].mean() * 100:.1f}%", style={"fontSize": "13px", "color": "#0284C7"}),
                    html.Div(f"Mean Entropy: {sel_df['entropy'].mean():.2f}", style={"fontSize": "13px", "color": "#475569"}),
                    html.P("Confusion Matrix updated to this subset. Double-click the scatter plot to clear selection.", style={"fontSize": "11px", "color": "#64748B", "marginTop": "8px", "fontStyle": "italic"}),
                ]),
                html.P("Tip: Click an individual point to inspect its metadata and feature diagnostics.", style={"fontSize": "12px", "color": "#64748B"}),
            ])

        data = None
        if click_data and click_data.get("points"):
            data = click_data["points"][0]
        elif hover_data and hover_data.get("points") and not has_selection:
            data = hover_data["points"][0]

        if data and "customdata" in data:
            sample_id, true_lbl, pred_lbl, conf, entropy_val, norm_val, filename = data["customdata"]
            conf, entropy_val, norm_val = float(conf), float(entropy_val), float(norm_val)
            is_error = true_lbl != pred_lbl

            status_color = "#DC2626" if is_error else "#16A34A"
            status_bg = "#FEF2F2" if is_error else "#F0FDF4"
            status_text = "MISCLASSIFICATION ERROR" if is_error else "CORRECT CLASSIFICATION"
            max_norm = float(df["feature_norm"].max())

            def gauge(label, value_text, frac, color):
                return html.Div(style={"marginBottom": "10px"}, children=[
                    html.Div(style={"display": "flex", "justifyContent": "space-between", "fontSize": "12px"}, children=[
                        html.Span(label, style={"color": "#475569"}),
                        html.Span(value_text, style={"fontWeight": "600", "color": color}),
                    ]),
                    html.Div(style={"height": "6px", "borderRadius": "3px", "backgroundColor": "#E2E8F0", "marginTop": "4px"}, children=[
                        html.Div(style={"height": "100%", "borderRadius": "3px", "width": f"{max(0, min(100, frac * 100))}%", "backgroundColor": color}),
                    ]),
                ])

            ent_color = "#DC2626" if entropy_val > 0.6 else "#16A34A"
            inspector = html.Div(children=[
                html.Div(style={"backgroundColor": status_bg, "color": status_color, "padding": "8px 12px", "borderRadius": "6px", "fontWeight": "600", "fontSize": "12px", "textAlign": "center", "marginBottom": "16px"}, children=status_text),
                html.Div(style={"fontSize": "13px", "lineHeight": "1.8"}, children=[
                    html.Div(children=[html.Strong("Sample ID: "), html.Span(sample_id, style={"fontFamily": "monospace"})]),
                    html.Div(children=[html.Strong("File: "), html.Span(filename, style={"fontFamily": "monospace", "wordBreak": "break-all"})]),
                    html.Div(children=[html.Strong("Ground Truth: "), html.Span(true_lbl, style={"color": "#0F172A", "fontWeight": "600"})]),
                    html.Div(children=[html.Strong("Model Prediction: "), html.Span(pred_lbl, style={"fontWeight": "600", "color": status_color})]),
                    html.Div(children=[html.Strong("Softmax Confidence: "), html.Span(f"{conf:.1%}", style={"color": "#0284C7", "fontWeight": "600"})]),
                ]),
                html.Hr(style={"border": "none", "borderTop": "1px solid #E2E8F0", "margin": "16px 0"}),
                html.H4("Feature Space Diagnostics", style={"fontSize": "13px", "fontWeight": "600", "color": "#0F172A", "marginBottom": "10px"}),
                gauge("Softmax Entropy (Uncertainty):", f"{entropy_val:.2f}", entropy_val, ent_color),
                gauge("Penultimate Layer L2 Norm:", f"{norm_val:.1f}", norm_val / max_norm, "#0284C7"),
            ])

        return cm_fig, sub_acc, sub_errs, sub_conf, inspector

    return app


if __name__ == "__main__":
    df_latent, class_names = load_dataset()
    print(f"[+] Loaded {len(df_latent)} samples, classes: {class_names}")
    app = build_app(df_latent, class_names)
    app.run(debug=False, port=8050)