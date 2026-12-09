# Explanations: methods, metrics, figures, dashboard and findings

## 1. The problem and the approach in one page

So the central question of this phase is:

> **Which images make the model hesitate, even when it is right, and why?**

We answer it in five moves:

1. **Probabilities** (step 2): where on the p(muffin) axis do images and errors live? Which images are *borderline*?
2. **Hypothesis test by intervention** (step 3): change images in controlled ways and see which changes shake the model.
3. **Explanation methods** (step 4): Grad-CAM, LIME and SHAP, compared per group and against each other.
4. **Representation space** (step 5): are borderline images between the classes inside the network?
5. **Training dynamics** (step 6, optional): when does the hesitation appear during training?

The dashboard (section 8) puts these views together interactively.

## 2. Key definitions

| Term | Definition |
|---|---|
| `p_muffin` | Model probability for class *muffin* (softmax of the two outputs). |
| `margin` | Logit difference `logit_muffin − logit_chihuahua`. >0 means muffin. Unlike probabilities it does not saturate near 0/1, so very confident images remain distinguishable. |
| `p_true` | Probability the model assigns to the *true* class. <0.5 = wrong. |
| **Borderline band** | `0.1 < p_muffin < 0.9`. A chosen threshold. Images in it are "borderline". |
| **Group** | Each image belongs to exactly one: **confident-correct** (right, outside the band), **borderline-correct** (right, inside the band), **wrong** (misclassified). |
| Penultimate embedding | The 2048 numbers entering the final layer: the model's internal description of an image. |
| `knn_other_class_frac` | Among the 10 images nearest to this one in embedding space (cosine distance), the share with the *other* true class. 0 = pure neighbourhood, 0.5 = fully mixed. |

## 3. The shared pipeline (`common.py`)

- **One model, one preprocessing.** `model.pth` = ResNet-50 + new 2-class head, preprocessing = Resize(256) → CenterCrop(224) → normalise
  (ImageNet mean/std). Every script imports the same functions.
- **Already-cropped images** (needed for perturbations, LIME, SHAP) go through a normalise-only path.
- **Consistency check:** step 1 compares its predictions with Phase II's human CSV. Agreement must be ~1.0.
- **Device:** CUDA → MPS (Apple) → CPU. `model.eval()` is always set.

## 4. Step 1: Precompute (`p2_01_precompute.py`)

For each test image it stores: logits, `p_muffin`, `margin`, group, **metadata** (width, height, resolution, shorter side, brightness, contrast,
saturation, mean R/G/B, edge density, `brown_frac`), the 2048-d penultimate embedding, pooled features of layer1–layer4, 10 nearest
neighbours, neighbour impurity, and a 2-D UMAP.

- `brown_frac` is a *proxy* for the colour hypothesis: share of pixels with warm hue (R > G > B) and moderate saturation.
- `edge_density` is the mean gradient magnitude, a rough measure of texture/detail.
- UMAP is for *visual exploration only*. Distances in it are distorted; use kNN impurity and probes for quantitative claims.

## 5. Step 2: Probability analysis (`p2_02_probability_analysis.py`)

**`fig_prob_distribution.png`**

- *Left:* histogram of p(muffin) per true class on a log axis, with the borderline band shaded. Most mass sits at 0 and 1;
  the interesting images are in the thin tails.
- *Right:* all images ranked by the probability of their true class, coloured by group. A steep "elbow" shows that only a small
  set of images is uncertain.

**Printed numbers (`prob_summary.txt`):** share of errors inside the band, how many borderline images are classified *correctly*
(invisible in an error list), and how sensitive this is to the band choice (0.02–0.98, 0.05–0.95, 0.1–0.9).

**`fig_source_breakdown.png`**: borderline rate and margins per source id and class, plus a Fisher exact test of "source 2 or 4 vs the rest".

**`fig_metadata_vs_prob.png`**: Spearman correlation between each metadata feature and `p_true`, per class, and the borderline rate by native image size.
**`fig_lowres_gallery.png`**: correct and incorrect low-resolution images (the feedback asked for these).
**`fig_most_borderline.png`**: the 15 images closest to p = 0.5.

### Results from the run

- 1184 images, 11 errors (0.93%), 49 borderline (4.1%), the most confident wrong prediction has confidence 0.87.
  → The model makes *no confident mistakes*; errors are uncertain predictions.
- 38 borderline images are **correct**, so the error list shows only 22% of the uncertain images.

- Spearman with `p_true`: for muffins `brown_frac` +0.25, `edge_density` +0.17, `saturation` +0.16 (all p < 0.001): browner, more detailed,
  more saturated muffins are classified more confidently. For chihuahuas, resolution (+0.14) and shorter side (+0.13) matter slightly.
  Brightness and contrast show no clear relation.7.

## 6. Step 3: Perturbations (`p2_03_perturbations.py`)

For each image we compute the model output on modified copies and record the **change in `p_true`** and whether the prediction **flips**.

| Perturbation | Removes / keeps | Question it answers |
|---|---|---|
| grayscale | removes colour; keeps shape + texture | Is the decision colour-driven? |
| blur (radius 4, 8) | removes fine texture; keeps coarse shape and colour | Does it rely on fine detail (chips, fur)? |
| patch shuffle (4×4) | destroys global shape; keeps local colour/texture | Does it use shape or only local statistics? |
| downscale to 32 px | simulates low resolution | Is low resolution a cause of hesitation? |
| brightness ×0.6 / ×1.4 | lighting change | Sensitivity to exposure |

**`fig_perturbations.png`**: boxplots of Δp(true class) by perturbation and group. Negative = the perturbation hurts the true class.

### Results from the run

Mean Δp(true) and flip rate:

| Perturbation | borderline-correct | confident-correct | wrong | flip: borderline / confident / wrong |
|---|---|---|---|---|
| grayscale | −0.044 | −0.018 | +0.015 | 13% / 0.3% / 27% |
| blur r=4 | −0.053 | −0.062 | +0.168 | 13% / 2.5% / 55% |
| blur r=8 | −0.222 | −0.240 | +0.096 | 37% / 13% / 36% |
| patch shuffle | +0.001 | −0.008 | +0.078 | 8% / 0.5% / 45% |
| downscale 32 px | −0.131 | −0.106 | +0.199 | 29% / 5.8% / 45% |
| brightness ×0.6 | +0.013 | −0.002 | −0.017 | 3% / 0% / 18% |
| brightness ×1.4 | −0.031 | −0.006 | +0.064 | 11% / 0% / 18% |


- **Borderline images flip far more often than confident ones** under almost every change (e.g. grayscale 13% vs 0.3%): they sit near the decision boundary, so small changes can tip them.
- **Mean colour effect is small** (grayscale Δ −0.04 for borderline), but 13% of borderline images flip, so colour matters for *some* of them. The simple claim "the model uses colour/texture rather than shape" is **not clearly supported**; the averages hide individual flips.
- **Fine detail and resolution matter**: blur and downscaling change probabilities clearly more than grayscale or brightness.
- **Patch shuffling barely changes the mean for borderline/confident images.** This is because the model is relying on local texture/colour statistics more than global shape (a typical property of CNNs).
- **Wrong images move toward the *true* class under blur/downscaling** The same fine detail that helps most images may mislead on these.
  With only 11 wrong images, these findings should be treated as a hypothesis.

## 7. Steps 4–6

### Step 4: Explanations (`p2_04_explanations.py`)

Methods (all explain the *predicted* class):

- **Grad-CAM** gradient-weighted activation map; fast, coarse (7×7 resolution).
- **LIME**: perturbs superpixels (SLIC, ~40 segments) and fits a local linear model; we keep positive weights. We use probabilities and `model.eval()`.
- **SHAP**: partition explainer with a blur masker; positive evidence summed over colour channels (500 evaluations by default; Phase I used 100).

All maps are reduced to a common **14×14 grid**, non-negative and normalised, then compared per group:

| Metric | Meaning |
|---|---|
| `centre_mass` | Share of attribution in the central box (25% of the area). ~0.25 = evenly spread; high = object-in-centre; low = border/background. |
| `iou_<a>_<b>` | Overlap (intersection over union) of the 20% most important cells of two methods. |
| `rho_<a>_<b>` | Spearman correlation of the two maps over all cells. |

Figures: `fig_expl_agreement.png` (the three metrics per group), `fig_expl_examples.png` (maps for two images per group).

Results (4 images per group → **12 images, preliminary**):

- Centre mass: Grad-CAM 0.47 / 0.36 / 0.25 and LIME 0.46 / 0.37 / 0.27 for confident / borderline / wrong. So for the **wrong** images the evidence lies mostly *outside* the centre (0.25 ≈ uniform), which is
  consistent with "the model looks at background or context for errors". SHAP does not show this pattern (0.43 / 0.50 / 0.27 for confident / borderline / wrong), so the methods disagree, and the sample is too small to conclude.
- Agreement between methods is moderate (ρ ≈ 0.3–0.4; IoU 0.2–0.38). Borderline images show a *higher* Grad-CAM–LIME IoU (0.38) than confident ones (0.22) - the opposite of the "disagreement on hard images" expectation. With 4 images per group this
  is noise-level; **run with ≥ 10 images per group** (the `wrong` group has 11 in total, so use all of them) before interpreting.
- Treat each method's maps as an *approximation* of what drives the output, not ground truth. Agreement across methods increases trust; disagreement is itself a finding.

### Step 5: Representation (`p2_05_representation.py`)

- **Layer-wise probe**: for layer1–layer4 we average-pool the features, fit a logistic regression with 5-fold cross-validation, and report accuracy per group, plus the cosine silhouette score.
  Run results: probe accuracy 0.94 (layer1) → 0.955 → 0.987 → **0.991** (layer4). For borderline images the probe reaches 0.71 → 0.76 → 0.95 → 0.92 and for the wrong images stays around 0.27–0.36 at *every* layer.
  → Class information is already largely present early, gets sharper in layer3/4, and the wrong images remain on the wrong side *at all depths*. They are not "mislabelled late"; they look atypical from the start. (11 images: indicative only.)
- **kNN impurity**: 0.009 (confident), **0.118 (borderline)**, **0.445 (wrong)**. 57% of borderline/wrong images have at least one other-class neighbour among 10, versus 4% of confident ones. This confirms that borderline images lie in **mixed neighbourhoods**
  of the embedding, not in a clean cluster.
- **Class-axis geometry** (`fig_knn_purity.png`): position along the line between the two class centroids and distance off that line, plus UMAP coloured by group.

### Step 6 (optional): Training dynamics

Because only the head is trained and the backbone is frozen, features are cached and the head is trained from scratch. Test probabilities are recorded every few steps.
`fig_training_dynamics.png` shows the p(true class) of each *final* group over training and the trajectory of each final error.

## 8. The dashboard explained

Start: `python -m streamlit run dashboard.py`. The **sidebar** filters affect all tabs: true class, group, p(muffin) range, source id, shorter image side, brightness, plus counters for selected images and errors.

### Tab 1: Overview

- **UMAP (left)**: each dot is an image placed by similarity of its internal representation. Choose the colour: `p_muffin` (blue = chihuahua-like, red = muffin-like),
  `group`, `correct`, image size, brightness, or source id. Click or lasso dots to select them.
  *What to look for:* where do yellow (borderline) and red (wrong) dots lie? Between the two clusters? Do they share a source id or size?
- **Histogram (right)**: p(muffin) per group with the borderline band shaded; log axis.
- **Selection summary (below)**: number of errors, number of borderline images and mean neighbour impurity of the selected dots, and a table with file names.

### Tab 2: Image inspector

Choose an image (list sorted from most to least uncertain; clicking in the UMAP preselects it).
Shows: image with true class and size; Grad-CAM, LIME and SHAP overlays (only for images processed in step 4); a bar of the two class probabilities with the
logit margin; and the **5 nearest neighbours** with true class and probability. *Mostly other-class neighbours* = the model's representation puts this image among the other class.

### Tab 3: What-if

Uses the selected image. Switch grayscale, blur, brightness, downscaling or patch shuffle; the model re-predicts instantly and shows the new p(muffin), the change and whether the class flipped.
This is the interactive version of step 3 for a single image.

### Tab 4: Insights

Numbers calculated live from the data (errors inside the band, borderline rate per source id and class, neighbour impurity per group) plus the figures saved by the steps. The text box is for **your**
interpretation. Everything on this tab is a fact from the data; the conclusions are yours to write.
