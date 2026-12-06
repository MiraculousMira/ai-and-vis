import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import io
import os
import tempfile
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from gradcam import GradCam
import math
from streamlit_drawable_canvas import st_canvas

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYERS = ["layer1", "layer2", "layer3", "layer4"]

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

st.set_page_config(page_title="GradCam Explorer", layout="wide")

def load_model(weights_bytes):
    state = torch.load(io.BytesIO(weights_bytes), map_location="cpu", weights_only=True)
    num_classes = state["fc.weight"].shape[0]

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(state)

    return model.to(DEVICE).eval(), num_classes

def evaluate(model, dataset):
    probs = []

    with torch.no_grad():
        for x, _ in DataLoader(dataset, batch_size=32):
            probs.append(torch.softmax(model(x.to(DEVICE)), dim=1).cpu())

    conf, pred = torch.cat(probs).max(dim=1)

    names = np.array(dataset.classes)
    true = np.array(dataset.targets)

    return pd.DataFrame({
        "filepath": [path for path, _ in dataset.samples],
        "true_label": names[true],
        "predicted_label": names[pred.numpy()],
        "confidence": conf.numpy(),
        "is_correct": pred.numpy() == true,
    })

def load_everything(weights_file, images_file, csv_file):
    model, _ = load_model(weights_file.getvalue())

    # The zip file should contain the test folder (test/<class>/<images>)
    tmp_dir = tempfile.mkdtemp()
    zipfile.ZipFile(images_file).extractall(tmp_dir)
    test_dir = os.path.join(tmp_dir, "test")
    dataset = datasets.ImageFolder(test_dir, transform=TRANSFORM)

    if csv_file is not None:
        df = pd.read_csv(csv_file)

        by_name = {Path(p).name: p for p, _ in dataset.samples}
        df["filepath"] = df["filepath"].map(lambda p: by_name.get(Path(p).name, p))

    else:
        df = evaluate(model, dataset)

    st.session_state["setup"] = {
        "cam": GradCam(model, MEAN, STD),
        "classes": dataset.classes,
        "df": df,
    }

def run_gradcam(cam, pil_img, layer, class_idx, alpha):
    cam.alpha = alpha
    x = TRANSFORM(pil_img.convert("RGB")).to(DEVICE)
    overlay = cam(x, layer, class_idx)
    return (overlay.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


@st.cache_data(show_spinner="Computing GradCam...")
def gallery_overlay(_cam, filepath, layer, class_idx, alpha):
    return run_gradcam(_cam, Image.open(filepath), layer, class_idx, alpha)


def gradcam_controls(classes):
    st.sidebar.header("GradCam")
    layer = st.sidebar.selectbox("Layer", LAYERS, index=3)
    explained = st.sidebar.selectbox("Explain class", ["Predicted class"] + classes)
    alpha = st.sidebar.slider("Heatmap opacity", 0.0, 1.0, 0.5, 0.05)
    class_idx = None if explained == "Predicted class" else classes.index(explained)

    return layer, class_idx, alpha

def setup_page():
    st.title("⚙️ Setup")

    weights_file = st.file_uploader("Model weights", type=["pth", "pt"])
    images_file = st.file_uploader("Test images (zip of the `test` folder)", type=["zip"])
    csv_file = st.file_uploader("Results CSV (optional, will be recreated if not provided)", type=["csv"])

    if st.button("Load", type="primary", disabled=not(weights_file and images_file)):
        with st.spinner("Loading..."):
            load_everything(weights_file, images_file, csv_file)

    if "setup" in st.session_state:
        df = st.session_state["setup"]["df"]
        st.success(f"✅ Loaded {len(df)} test images, accuracy {df["is_correct"].mean():.2%}")

        if st.button("Open GradCam explorer", type="primary"):
            st.switch_page(EXPLORER_PAGE)


def explorer_page():
    if "setup" not in st.session_state:
        st.switch_page(SETUP_PAGE)

    st.title("🔬 GradCam Explorer")

    cam = st.session_state["setup"]["cam"]
    classes = st.session_state["setup"]["classes"]
    df = st.session_state["setup"]["df"]

    layer, class_idx, alpha = gradcam_controls(classes)

    with st.sidebar:        
        st.header("Filter")
        correctness = st.radio("Predictions", ["All", "Correct", "Wrong"])
        true_sel = st.multiselect("True label", classes, default=classes)
        pred_sel = st.multiselect("Predicted label", classes, default=classes)
        order = st.selectbox("Sort by", ["Confidence from high to low", "Confidence from low to high"])

    view = df[df["true_label"].isin(true_sel) & df["predicted_label"].isin(pred_sel)]

    if correctness != "All":
        view = view[view["is_correct"] == (correctness == "Correct")]

    if order == "Confidence from high to low":
        view = view.sort_values("confidence", ascending=False)

    else:
        view = view.sort_values("confidence", ascending=True)


    if view.empty:
        st.warning("No images match the filters.")
        st.stop()

    st.caption(f"{len(view)} of {len(df)} images with an accuracy of: {view["is_correct"].mean():.1%}")

    # Display grid of heatmaps with 3 rows and 4 columns
    n_rows = 3
    n_cols = 4

    elems_per_page = n_cols * n_rows
    n_pages = math.ceil(len(view) / elems_per_page)

    curr_page = st.number_input("Page", 1, n_pages, 1) if n_pages > 1 else 1
    page_rows = view.iloc[(curr_page - 1) * elems_per_page : curr_page * elems_per_page]

    for start in range(0, len(page_rows), n_cols):
        row_slice = page_rows.iloc[start : start + n_cols].itertuples()
        cols = st.columns(n_cols)

        for col, row in zip(cols, row_slice):
            overlay = gallery_overlay(cam, row.filepath, layer, class_idx, alpha)
            mark = "✅" if row.is_correct else "❌"
            caption = f"{mark} true: {row.true_label} | pred: {row.predicted_label} ({row.confidence:.0%})"

            with col:
                st.image(overlay, caption=caption, width="stretch")

def predict_pil(model, pil_img, classes):
    x = TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    conf, idx = probs.max(dim=0)
    return classes[idx.item()], conf.item()



def single_image_exploration():
    st.title("🔎 Single Image Exploration")

    if "setup" not in st.session_state:
        st.switch_page(SETUP_PAGE)

    uploaded = st.file_uploader("Upload one image", type=["png", "jpg", "jpeg"])

    if uploaded:
        bg = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns(2)

        with col2:
            mode = st.selectbox("Tool", ["rect", "freedraw"], format_func=lambda m: "Rectangle" if m == "rect" else "Freehand")
            color = st.color_picker("Color", "#FF0000")
            stroke_width = st.slider("Stroke width", 1, 25, 3)

        fill_color = color if mode == "rect" else ""

        with col1:
            canvas = st_canvas(
                fill_color=fill_color,
                stroke_width=stroke_width,
                stroke_color=color,
                background_image=bg,
                drawing_mode=mode,
                height=int(600 * bg.height / bg.width),
                width=600,
                return_image_data=True,
                key="canvas",
            )

        st.subheader("GradCam Comparison")

        cam = st.session_state["setup"]["cam"]
        classes = st.session_state["setup"]["classes"]

        layer, class_idx, alpha = gradcam_controls(classes)

        orig_cam = run_gradcam(cam, bg, layer, class_idx, alpha)
        orig_label, orig_conf = predict_pil(cam.model, bg, classes)

        left, right = st.columns(2)
        with left:
            st.write("Unmodified")
            st.image(orig_cam, caption=f"Pred: {orig_label} ({orig_conf:.1%})", width="stretch")

        merged = bg.convert("RGB")

        if canvas.image_data is not None:
            arr = np.asarray(canvas.image_data)
            bg_rgba = bg.convert("RGBA")
            fg = Image.fromarray(arr.astype(np.uint8)).resize(bg_rgba.size)
            merged = Image.alpha_composite(bg_rgba, fg).convert("RGB")

        mod_cam = run_gradcam(cam, merged, layer, class_idx, alpha)
        mod_label, mod_conf = predict_pil(cam.model, merged, classes)

        with right:
            st.write("Modified")
            st.image(mod_cam, caption=f"Pred: {mod_label} ({mod_conf:.1%})", width="stretch")


SETUP_PAGE = st.Page(setup_page, title="Setup", icon="⚙️", default=True)
EXPLORER_PAGE = st.Page(explorer_page, title="GradCam Explorer", icon="🔬")
SINGLE_IMAGE_EXPLORATION_PAGE = st.Page(single_image_exploration, title="Single Image GradCam", icon="🔎")


if __name__ == "__main__":
    st.navigation([SETUP_PAGE, EXPLORER_PAGE, SINGLE_IMAGE_EXPLORATION_PAGE]).run()