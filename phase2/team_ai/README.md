# Phase II (AI-aided pair): Where does the muffin-vs-chihuahua model hesitate?

Vis4AI lab, Phase II ("What did the model learn?"). Team: *semi motivated team*.

Model under study: **ResNet-50** (ImageNet weights), new final layer 2048→2, **only the head was trained** for 3 epochs
(`step1_baseline_inference.py`), saved as `model.pth`. Task: classify images as `chihuahua` (class 0) or `muffin` (class 1).
Test set: 1184 images (640 chihuahua, 544 muffin).

Core idea: the model is ~99% accurate, so an error list alone says little. Following the instructors' hint, we analyse the
**predicted probabilities**: which images does the model get right *but with hesitation*, and what do they have in common?
See `explanations.md` for the reasoning, every metric and every figure. This file is the practical guide.

---

## 1. What is in this folder

| File | Purpose |
|---|---|
| `common.py` | Shared code: model loading, preprocessing, device choice |
| `p2_01_precompute.py` | Runs the model once on all test images; saves probabilities, metadata, embeddings, UMAP, kNN. |
| `p2_02_probability_analysis.py` | Probability distributions, borderline band, breakdown by source id and metadata, galleries. |
| `p2_03_perturbations.py` | Counterfactual tests: grayscale, blur, patch shuffle, downscale, brightness. |
| `p2_04_explanations.py` | Grad-CAM, LIME, SHAP on a stratified sample + agreement between the methods. |
| `p2_05_representation.py` | Layer-wise class separation, kNN purity, class-axis geometry. |
| `p2_06_training_dynamics.py` | *Optional.* Re-trains the head and tracks borderline images over training steps. |
| `dashboard.py` | Interactive Streamlit dashboard. |
| `explanations.md` | Detailed explanation of methods, metrics, figures, findings and caveats. |

All generated outputs are written to `<project root>/phase2/team_ai/phase2_out/` by default. Set `P2_OUT` to override this location.

## 2. What you need beforehand

The project root is the directory containing `data/`, `model.pth`, and `model_eval_results.csv`:

```
<project root>/
├── model.pth                    # trained weights
├── model_eval_results.csv     
├── data/
│   ├── test/
│   │   ├── chihuahua/*.jpg
│   │   └── muffin/*.jpg
│   └── train/                   # optional, used only by step 6
│       ├── chihuahua/*.jpg
│       └── muffin/*.jpg
├── download_dataset.py
└── phase2/
    └── team_ai/
        ├── common.py
        ├── p2_01_precompute.py
        ├── p2_02_probability_analysis.py
        ├── p2_03_perturbations.py
        ├── p2_04_explanations.py
        ├── p2_05_representation.py
        ├── p2_06_training_dynamics.py
        └── dashboard.py
```

The test data comes from `download_dataset.py` (Kaggle: *muffin-vs-chihuahua-image-classification*).

All scripts resolve their paths from `phase2/team_ai/common.py`, so they do not depend on the terminal's working directory:

- Model: `<project root>/model.pth`
- Phase I CSV: `<project root>/model_eval_results.csv`
- Test images: `<project root>/data/test/`
- Training images: `<project root>/data/train/`
- Outputs: `<project root>/phase2/team_ai/phase2_out/`

The CSV contains Windows-style paths; `common.py` rewrites them to `<project root>/data/test/<class>/<file>` automatically.
To use a different test directory, set `DATA_ROOT=/absolute/path/to/test`.

## 3. Step-by-step guide

Run the commands from the project root or from `phase2/team_ai/`. The examples below use the team-AI directory.

### Step 0: Environment (once)

**macOS / Linux**

```bash
cd <project root>
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision umap-learn pyarrow lime shap opencv-python \
            streamlit plotly scikit-learn scikit-image seaborn scipy tqdm pandas matplotlib
cd phase2/team_ai
```

**Windows (PowerShell)**

```powershell
cd <project root>
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision umap-learn pyarrow lime shap opencv-python streamlit plotly scikit-learn scikit-image seaborn scipy tqdm pandas matplotlib
cd phase2\team_ai
```

`opencv-python` is required by SHAP's image masker. Without it step 4 fails with `No module named 'cv2'`.

**Which device is used?** `common.py` picks NVIDIA GPU (`cuda`) → Apple GPU (`mps`) → CPU automatically.
On a Mac also run `export PYTORCH_ENABLE_MPS_FALLBACK=1` (lets unsupported operations fall back to the CPU).
Force a device with `DEVICE=cpu` (or `cuda`, `mps`) in front of any command.

Quick check:

```bash
python -c "import torch; print(torch.backends.mps.is_available() or torch.cuda.is_available())"
```

### Step 1: Precompute (≈ 15 s on Apple GPU, ~1–2 min on CPU)

```bash
python p2_01_precompute.py
```

Look at the first printed lines:

```
agreement with model_eval_results.csv predictions: 1.0000     <- must be ~1.0
max |confidence diff| vs CSV: ...                              <- should be tiny
```

If agreement is clearly below ~0.99, the wrong weights or preprocessing are in use. Stop and fix that first.
A confidence difference of a few hundredths can come from running on a different device than the one used for the
CSV; re-run with `DEVICE=cpu` to check, and use the CPU run for the numbers you present.

Outputs:

- `<project root>/phase2/team_ai/phase2_out/per_image.parquet`
- `<project root>/phase2/team_ai/phase2_out/emb_penultimate.npy`
- `<project root>/phase2/team_ai/phase2_out/emb_layers.npz`

### Step 2: Probability analysis (seconds)

```bash
python p2_02_probability_analysis.py
```

Outputs are in `<project root>/phase2/team_ai/phase2_out/`:

- `fig_prob_distribution.png`
- `fig_source_breakdown.png`
- `fig_metadata_vs_prob.png`
- `fig_lowres_gallery.png`
- `fig_most_borderline.png`
- `prob_summary.txt`

### Step 3: Perturbations (≈ 1 min)

```bash
python p2_03_perturbations.py          # all 1184 images
python p2_03_perturbations.py 10       # quick test: 10 images per group
```

Outputs are `pert_results.csv` and `fig_perturbations.png` in `phase2/team_ai/phase2_out/`. Mean changes and flip rates are printed.

### Step 4: Explanations (slow: LIME and SHAP)

```bash
python p2_04_explanations.py 4         # 4 images per group = 12 images, ≈ 1.5 min on Apple GPU
python p2_04_explanations.py 10        # better for the presentation (≈ 5 min)
```

Cost is roughly (number of images) × (LIME + SHAP time). Raise quality with:

```bash
LIME_N=1000 SHAP_EVALS=1000 python p2_04_explanations.py 10
```

Outputs are in `phase2/team_ai/phase2_out/`: `expl_maps.npz`, `expl_metrics.csv`, `fig_expl_agreement.png`, and `fig_expl_examples.png`.

### Step 5: Representation analysis (seconds)

```bash
python p2_05_representation.py
```

Outputs are `fig_layerwise.png`, `fig_knn_purity.png`, and `repr_summary.txt` in `phase2/team_ai/phase2_out/`.

### Step 6 (optional): Training dynamics

No `TRAIN_ROOT` override is needed when the training images are at `<project root>/data/train/`:

```bash
python p2_06_training_dynamics.py
```

To override the training directory:

```bash
TRAIN_ROOT=/absolute/path/to/train python p2_06_training_dynamics.py
```

Re-trains the head with the same settings as `phase1/team-ai/step1_baseline_inference.py` and records p(muffin) for every test image
every few steps (`EVERY=5` by default). Outputs are `train_dynamics.csv` and `fig_training_dynamics.png` in `phase2/team_ai/phase2_out/`.
It will not reproduce `<project root>/model.pth` exactly (random initialisation and augmentation differ), but shows *when* borderline behaviour emerges.

### Step 7: Dashboard

```bash
python -m streamlit run dashboard.py
```

Opens at http://localhost:8501. Use `python -m streamlit` rather than a standalone `streamlit` command so the virtual environment's package is used.
Run steps 1 (required) and 4 (optional, for heatmaps) first. Stop with `Ctrl+C`. The dashboard is explained tab by tab in `explanations.md`.

### Run everything in one go

From `phase2/team_ai/`:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1      # Mac only
python p2_01_precompute.py && python p2_02_probability_analysis.py && python p2_03_perturbations.py \
  && python p2_04_explanations.py 8 && python p2_05_representation.py && python -m streamlit run dashboard.py
```

## 4. Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `<project root>/model.pth` | weights file |
| `EVAL_CSV` | `<project root>/model_eval_results.csv` | Phase I predictions used as a consistency check |
| `DATA_ROOT` | `<project root>/data/test` | folder containing `chihuahua/` and `muffin/` |
| `TRAIN_ROOT` | `<project root>/data/train` | training images (step 6 only) |
| `P2_OUT` | `<project root>/phase2/team_ai/phase2_out` | output folder |
| `DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `LIME_N`, `SHAP_EVALS` | 600, 500 | samples / evaluations per explained image |
| `EVERY` | 5 | checkpoint interval (steps) in step 6 |

Relative environment-variable values are resolved from the project root. Absolute values are used unchanged.

On Windows PowerShell set variables with `$env:DEVICE="cpu"` instead of `export`.
