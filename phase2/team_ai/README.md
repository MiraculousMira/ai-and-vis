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
| `common.py` | Shared code: model loading, preprocessing, device choice, groups. Every script imports it. |
| `p2_01_precompute.py` | Runs the model once on all test images; saves probabilities, metadata, embeddings, UMAP, kNN. |
| `p2_02_probability_analysis.py` | Probability distributions, borderline band, breakdown by source id and metadata, galleries. |
| `p2_03_perturbations.py` | Counterfactual tests: grayscale, blur, patch shuffle, downscale, brightness. |
| `p2_04_explanations.py` | Grad-CAM, LIME, SHAP on a stratified sample + agreement between the methods. |
| `p2_05_representation.py` | Layer-wise class separation, kNN purity, class-axis geometry. |
| `p2_06_training_dynamics.py` | *Optional.* Re-trains the head and tracks borderline images over training steps. |
| `dashboard.py` | Interactive Streamlit dashboard. |
| `AI_RECORD_PHASE2_template.md` | Template for the required AI-interaction record (edit it!). |
| `explanations.md` | Detailed explanation of methods, metrics, figures, findings and caveats. |

All outputs are written to `phase2_out/` (change with `P2_OUT`).

## 2. What you need beforehand

Place these in the **same folder you run the commands from** (the "repo root"):

```
<repo root>/
├── model.pth                    # trained weights
├── model_eval_results.csv       # Phase I predictions (used as a consistency check)
├── data/
│   └── test/
│       ├── chihuahua/*.jpg
│       └── muffin/*.jpg
│   └── train/ ...               # only needed for the optional step 6
└── (all files of this folder: common.py, p2_0*.py, dashboard.py)
```

The test data comes from `download_dataset.py` (Kaggle: *muffin-vs-chihuahua-image-classification*).
The CSV contains Windows-style paths; `common.py` rewrites them to `data/test/<class>/<file>` automatically.
If your images are elsewhere, set `DATA_ROOT=/path/to/data/test`.

## 3. Step-by-step guide

### Step 0: Environment (once)

**macOS / Linux**

```bash
cd <repo root>
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision umap-learn pyarrow lime shap opencv-python \
            streamlit plotly scikit-learn scikit-image seaborn scipy tqdm pandas matplotlib
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision umap-learn pyarrow lime shap opencv-python streamlit plotly scikit-learn scikit-image seaborn scipy tqdm pandas matplotlib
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

Output: `phase2_out/per_image.parquet`, `emb_penultimate.npy`, `emb_layers.npz`.

### Step 2: Probability analysis (seconds)

```bash
python p2_02_probability_analysis.py
```

Output: `fig_prob_distribution.png`, `fig_source_breakdown.png`, `fig_metadata_vs_prob.png`, `fig_lowres_gallery.png`,
`fig_most_borderline.png`, `prob_summary.txt` (the numbers to quote in your slides).

### Step 3: Perturbations (≈ 1 min)

```bash
python p2_03_perturbations.py          # all 1184 images
python p2_03_perturbations.py 10       # quick test: 10 images per group
```

Output: `pert_results.csv`, `fig_perturbations.png`; mean change and flip rates are printed.

### Step 4: Explanations (slow: LIME and SHAP)

```bash
python p2_04_explanations.py 4         # 4 images per group = 12 images, ≈ 1.5 min on Apple GPU
python p2_04_explanations.py 10        # better for the presentation (≈ 5 min)
```

Cost is roughly (number of images) × (LIME + SHAP time). Raise quality with
`LIME_N=1000 SHAP_EVALS=1000 python p2_04_explanations.py 10`.
Output: `expl_maps.npz` (used by the dashboard), `expl_metrics.csv`, `fig_expl_agreement.png`, `fig_expl_examples.png`.

### Step 5: Representation analysis (seconds)

```bash
python p2_05_representation.py
```

Output: `fig_layerwise.png`, `fig_knn_purity.png`, `repr_summary.txt`.

### Step 6 (optional): Training dynamics

```bash
TRAIN_ROOT=data/train python p2_06_training_dynamics.py
```

Re-trains the head with the same settings as `step1_baseline_inference.py` and records p(muffin) of every test image
every few steps (`EVERY=5` by default). Output: `train_dynamics.csv`, `fig_training_dynamics.png`.
It will not reproduce `model.pth` exactly (random initialisation and augmentation differ) but shows *when* borderline
behaviour emerges.

### Step 7: Dashboard

```bash
python -m streamlit run dashboard.py
```

Opens at http://localhost:8501. Use `python -m streamlit` (not just `streamlit`) so the Streamlit of your virtual
environment is used. Stop with `Ctrl+C`. Run steps 1 (required) and 4 (optional, for the heatmaps) first.
The dashboard is explained tab by tab in `explanations.md`.

### Run everything in one go

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1      # Mac only
python p2_01_precompute.py && python p2_02_probability_analysis.py && python p2_03_perturbations.py \
  && python p2_04_explanations.py 8 && python p2_05_representation.py && python -m streamlit run dashboard.py
```

## 4. Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `model.pth` | weights file |
| `EVAL_CSV` | `model_eval_results.csv` | Phase I predictions |
| `DATA_ROOT` | `data/test` | folder containing `chihuahua/` and `muffin/` |
| `TRAIN_ROOT` | `data/train` | training images (step 6 only) |
| `P2_OUT` | `phase2_out` | output folder |
| `DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `LIME_N`, `SHAP_EVALS` | 600, 500 | samples / evaluations per explained image |
| `EVERY` | 5 | checkpoint interval (steps) in step 6 |

On Windows PowerShell set variables with `$env:DEVICE="cpu"` instead of `export`.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `zsh: bad pattern: #` | You pasted a line with an inline `# comment` into zsh. Omit the comment part, or run `setopt interactive_comments`. |
| `No module named 'cv2'` | `pip install opencv-python` (needed by SHAP). |
| `ModuleNotFoundError: streamlit.cli` | A different, old Streamlit (e.g. from conda *base*) was started. Use `python -m streamlit run dashboard.py` inside the venv. |
| `FileNotFoundError` for an image | `DATA_ROOT` is wrong, or the images were not downloaded (`python download_dataset.py`). |
| Agreement with CSV is low | Wrong `MODEL_PATH`, or preprocessing changed. The model must be the one from `step1_baseline_inference.py`. |
| Strange numbers / NaN on Mac | Run the step with `DEVICE=cpu`. |
| Dashboard shows "not precomputed" for heatmaps | Only the sampled images of step 4 have Grad-CAM/LIME/SHAP. Increase the number given to step 4. |
| UMAP warnings (`compatibility_layout`, `n_jobs`) | Harmless. |
| `Passing palette without assigning hue` | Harmless seaborn deprecation warning. |
| Step 4 very slow | Lower the number of images, `LIME_N` and `SHAP_EVALS`; use a GPU. |

## 6. For the submission

- Put the code, `README.md`, `explanations.md`, the **edited** `AI_RECORD_PHASE2_template.md` (rename it, fill in prompts, accepted/modified/rejected
  suggestions and failures) and the figures in your public GitHub repository.
- `step3_plots.py` from Phase I draws **synthetic** data, not model output. Fix it or do not present it.
- The two pairs' LIME scripts from Phase I (`lime_batch.py`, `lime_check.py`) lack `model.eval()` and softmax and use a different
  model (`finetune.py`); do not mix their results with this pipeline without fixing that.
- Keep the AI record honest: it should include the failures that were found (see `explanations.md`, section 9).
