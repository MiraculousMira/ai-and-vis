# Project: Muffin vs. Chihuahua Model Investigation
**Team Name:** Semi-Motivated Team  
**Track:** Vis4AI — Phase I (AI-Aided Pair)

---

## 🎯 Overview & Goal

The goal of this phase is to analyze how a **ResNet-50** model behaves when classifying images from the classic **Muffin vs. Chihuahua** dataset. We treat the model as a black box—focusing on inputs, confidence levels, edge cases, and visual patterns to discover *why* and *when* the model makes mistakes.

---

## 🗺️ Project Roadmap (Phase I)

### Step 1: Baseline Inference & Error Extraction
* **Goal:** Run the dataset through ResNet-50 and capture output predictions alongside confidence scores.
* **Key Tasks:**
  * Extract true labels vs. predicted labels.
  * Compute confidence/softmax scores.
  * Isolate correct predictions, misclassifications, and high-confidence errors (e.g., predicted Muffin with 95% confidence on a Chihuahua).

### Step 2: Automated Feature Enrichment & Latent Space Analysis
- **Goal:** Extract rich, quantitative insights into model behavior and failure modes.
- **Key Tasks:**
  - **Deep Feature Extraction:** Pass the test dataset through ResNet-50’s penultimate layer to extract 2,048-dimensional latent feature vectors.
  - **Dimensionality Reduction (UMAP):** Project high-dimensional features into a 2D manifold to visualize structural class separation, cluster groupings, and the ambiguous "bridge" region where model confidence drops.
  - **Automated Heuristics & Image Statistics:** Extract zero-cost metadata via Python (`Pillow`/NumPy) to surface hidden biases without human intervention:
    - *Color Channel Intensity (RGB):* Analyze color distributions to isolate environmental outliers.
    - *Resolution & Size Breakdown:* Compare image dimensions against the dataset mean to measure how low-resolution inputs impact error rates.
    - *Brightness Quartiles:* Assess lighting distribution across dark, medium, and bright quartiles to identify illumination-based failure modes.

### Step 3: Interactive Visual Analytics Dashboard
* **Goal:** Move beyond aggregate accuracy metrics by building an interactive visual analytics framework to evaluate model error clusters.
* **Key Tasks:**
  * Project high-dimensional ResNet-50 feature space representations into 2D using UMAP.
  * Develop an interactive dashboard featuring a stateful embedding scatter plot with hover diagnostics and linked lasso/box region selection.
  * Integrate dynamic UI components.

---

## 📝 Mandatory AI Collaboration Log (AI-Aided Pair)

*As per assignment rules, we document how GenAI supported our analytical process.*

### 1. Key Prompts & Analytical Impact
| Task / Goal | Key Prompt Used | Output / AI Suggestion | Action Taken (Accepted / Modified / Rejected) |
| :--- | :--- | :--- | :--- |
| Plan roadmap | *"I want to plan with you on how to best fulfill this courses task. Course description: ...  We chose this model and dataset: \<link\>. Furthermore we would like to use resnet-50 as a comparison. We thought about tagging the images and see if there are tags where the model struggles or has interesting behaviour but I am open for different approaches if you have some"* | *README you are currently reading* | *Modified: reprompted for markdown format and accepted afterwards* |
| Step 1 script | *"Looks good, then lets start with step 1. Can you give me a python script? I will make the environment work."* | step1_baseline_inference.py | Modified: needed to reprompt since training was not implemented, accepted afterwards |
| Step 2 implementation options | *"Ok how would we best tackle step 2? I have access to an llm AI agent that could look at each picture, but I think this is highly inefficient. What would be quick and easy alternatives for tagging the pictures?"* | 3 options: <ul><li> The Embedding & Clustering Shortcut (Recommended)</li><li> Simple Heuristics & Image Statistics </li><li> Batched / Sampled VLM Tagging</li></ul> | Accepted option 1 and 2 |
| Step 2 notebook | *"I think I want to do 1 and 2. For visualizing this a jupyter notebook would be best right?"*| step2_analysis.ipynb | Modified: some refactoring and reprompting for interesting visualizations, accepted afterwards|
| Step 3 Dashboard | *"Analyse step one and two implementations. is it ready for step three? Propose a detailed plan for step three."* | AI proposed an interactive visual analytics dashboard with linked brushing. | **Accepted & Expanded:** Shifted from simple HTML generation to a local web app (Dash/Plotly) to enable deep exploratory analysis. |
| Interactive State | *"can we make the confusion matrix adaptable to the selected samples?"* | AI identified callback conflict wiping selections and proposed decoupled state handling. | **Accepted:** Decoupled canvas dependencies so lasso bounds remain active while recalculating dynamic metrics. |

---

### 2. Observed AI Failure Patterns
* *Unconventional/Contextual Muffins:* Muffins that dont really look like muffins threw the model off. For example: nut bar wrapper with blueberry muffin flavour written on it (75% confident), muffin ingredients in bowls next to each other (54%) or small muffins in front of something else like tabaco pouches (67% for bigger and 79% for smaller version).
* *Carricature Dogs:* The model seems to struggle with drawn pictures of Chihuahuas, e.g. christmastree decoration (55%) or picture on dog food (63%, but very small resolution).
* *Out-of-Distribution (OOD) Dataset Noise:* For reasons unknown, the muffin test set contains stray images of plants (e.g., cannabis buds). Interestingly, the model produced its highest-confidence errors on these anomalies (80%–86%), likely mistaking dense textures or pistils for dog fur.
* *Oversimplified Visual Mockups:* When asked to generate visual previews for data points, the model initially defaulted to rigid placeholder graphics that failed to capture real-world data, risking misleading interpretations of model behavior.


### 3. Emerging Best Practices for AI in Model Analysis
* **Rule 1:** Refactoring code together with AI makes it a lot easier and faster. Most of the time models produce code that is nearly there, but needs some polishing.
* **Rule 2:** Do not take the very first version of a visualization. Refinement with the AI can make it way more interesting.
* **Rule 3:** Do not hesitate to push back. The AI often defaults to basic shortcuts, so giving direct, critical feedback is necessary to get useful outputs.
* **Rule 4:** Trust the raw data over the AI. AI tools are great for speeding up tagging and analysis, but you still need to double check their outputs against the actual dataset.

---

### 💡 How AI Broadened Analysis & Interaction (AI-Aided Scope)
* **Broader Analytical Scope:** Using AI assisted heuristic tagging and embedding clustering (Step 2) allowed us to analyze visual features across the entire dataset without manual time intensive annotations.

## 🔎 Findings and Goals

### Step 1
**Goal:** Train model and save classification results.

### Step 2
**Goal:** Analyse different input properties to find out what makes the model fail. Furthermore map out the images using UMAP.

**Key findings**

There is no color channel that shows more influence on errors than the others. Low resolution ( < mean) pictures get misclassified twice as likely. Furthermore are most errors find in very dark or very bright pictures.

UMAP shows 2 distinct cluster with a big gap as expected for out 2 class problem. There is a bridge region in the middle with some misclassifications that had low confidence score, which also makes sense. The other errors are quite scattedered over both clusters.

### Step 3
**Goal:** The interactive dashboard (`step3_dashboard.py`) moves beyond global accuracy and lets us inspect how ResNet-50 behaves across regions of its 2D UMAP feature manifold. It links a lasso-selectable scatter plot to an adaptive confusion matrix, regional error statistics, and uncertainty signals (softmax entropy, feature L2 norm).

**Key findings (test set, N = 1184: 640 chihuahua, 544 muffin)**

*Overall performance*
- **Accuracy:** 99.32% (1176 correct, 8 errors).
- **Confusion matrix:** 638 chihuahuas and 538 muffins classified correctly. 2 chihuahuas were predicted as muffin and 6 muffins as chihuahua.
- **Per-class recall:** 99.7% for chihuahua and 98.9% for muffin. Errors lean towards muffins being called chihuahuas, but with 8 errors this could be chance.
- **Overall confidence:** the model is very sure of itself. The median is 99.87% and the mean is 98.5%.

*Confidence and errors*
- **Errors are low-confidence:** error confidence ranges from 51.6% to 86.8% (mean 76.0%), versus 98.6% on average for correct predictions.
- **Confidence works as an error signal on this test set:** no errors occur at confidence ≥ 0.90 (1136 images, 96% of the set). A 0.90 threshold would flag the remaining 48 images for review and catch all 8 errors. With so few errors and the threshold chosen on the test set itself, this is indicative rather than validated.

| Min. confidence | Images kept | Errors remaining | Accuracy |
|---|---|---|---|
| none | 1184 | 8 | 99.32% |
| ≥ 0.80 | 1161 | 3 | 99.74% |
| ≥ 0.90 | 1136 | 0 | 100% |

- **Calibration is reasonable:** at 0.90 and above, every prediction is correct (1136 of 1136). Between 0.7 and 0.9, accuracy is 75–88%, roughly matching the stated confidence (small bins of 16 and 25 images).
- **Highest-confidence errors** are muffin-labeled images predicted as chihuahua (see failure patterns above).

## 🚀 Setup & Execution

To set up the environment and run the analysis pipeline, follow these steps:

```bash
# 1. Download dataset
python download_dataset.py
cd team-ai

# 2. Install dependencies
pip install torch torchvision numpy pandas matplotlib seaborn pillow scikit-learn tqdm umap-learn plotly dash jupyter kagglehub

# 3. Run Step 1: Baseline Inference
python step1_baseline_inference.py

# 4. Explore Step 2: Feature Tagging & Embeddings
jupyter notebook step2_analysis.ipynb

# 5. Launch the Step 3 Interactive Visual Analytics Dashboard
python step3_dashboard.py
```