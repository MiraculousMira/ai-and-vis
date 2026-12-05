# AI interaction record: Phase II (AI-aided pair)

**Team:** semi motivated team
**AI used:** Claude (Phase II). Gemini was used in Phase I.
**AI-aided pair in Phase II:** *(add names)*  |  **Human-only pair in Phase II:** *(add names)*

> Draft written from the actual chat. **Check every "Action taken" cell and edit it so it matches what you really did.**

---

### 0. Initial pipeline suggested by the AI (requested in the Phase I feedback)

*Phase I (Gemini), to be completed from your own Gemini chat:* the roadmap proposed (1) fine-tuning/baseline inference of ResNet-50, (2) tagging every test image
with a Vision-Language Model to find tags where the model struggles, (3) clustering of embeddings (K-Means) to find error groups, (4) an interactive exploration tool.
Changes we made: VLM tagging replaced by cheap image statistics (RGB, brightness quartiles, resolution via Pillow/NumPy) + ResNet-50 embeddings + UMAP; K-Means replaced by UMAP with numbered error annotations;
the web app was kept local (Dash/Plotly) with linked brushing.

*Phase II (Claude), initial suggestion:* analyse probabilities instead of only errors (borderline band), test a colour/texture hypothesis with perturbations, compare Grad-CAM/LIME/SHAP per group,
analyse layers with probes/kNN, track checkpoints during training, and build a Streamlit dashboard. Changes: see table.

---

### 1. Key Prompts & Analytical Impact

| Task / Goal | Key Prompt Used | Output / AI Suggestion | Action Taken (Accepted / Modified / Rejected) |
| :--- | :--- | :--- | :--- |
| Plan Phase II | *"i need your help with planning this. We are now in Part II as the AI aided team. here is our feedback from phase 1 ... Can you help me plan what to make now in phase 2 as the ai aided team? We use the muffin and chihuahua dataset and a ResNet50 trained for 3 epochs"* | Plan: probability analysis, hypothesis tests, representation analysis, method agreement, AI record; Streamlit + Plotly dashboard design. Also listed inconsistencies in our Phase I code (two different trained models, LIME without `model.eval()`/softmax, non-existent `torch.func.rearrange`, SHAP with only 100 evaluations). | **Accepted & expanded:** we added the instructors' hint (analyse probabilities) as the core of the analysis. |
| Choose model and data | *"i think you can use model.pth for now and look at the csv."* | Single consistent model (`model.pth` = step 1 model), scripts `p2_01` ... `p2_06`, `dashboard.py`; first real result from the CSV: all 11 errors lie in the borderline band; borderline muffins concentrate in source ids 2 and 4. | **Modified:** we ran everything ourselves; the AI could not see the images (see failures). |



*(Add rows for every further prompt that changed your analysis, e.g. the questions you asked after looking at the figures.)*

---

### 2. Failure patterns observed in AI-assisted work (Phase II)

* **Double preprocessing:** the first draft of the perturbation/explanation scripts resized and cropped already-cropped images again, so explanations would have described a different image than the one the model classified. Found by testing two code paths that must agree.
* **Library API drift:** a Grad-CAM forward hook returned a handle (PyTorch then replaces the layer output); a LIME argument that does not exist in the installed version; pandas 3 `groupby.apply` dropping the grouping column; SHAP needs `opencv-python`.
* **Environment blindness:** the AI had no access to the images or to a Mac. All image-based code was tested only on random synthetic images; real results exist only where we ran the code. The first version had no MPS support.
* **Instructions that were not copy-paste safe:** inline `# comments` broke in zsh; the conda *base* Streamlit shadowed the venv one.
* **Over-interpretation:** an early reading of the perturbation table ("colour hypothesis weak") looked only at mean changes; flip rates showed that colour matters for some borderline images. Another sentence about class-axis geometry was not supported by the numbers and was removed.
* **Incomplete reading of our files:** the AI first read only the `.py` and `.md` files, not the notebooks, CSV or weights, and said so; its first plan was therefore based on partial information.
* **Phase I issues found by the AI in our own code** (useful for the comparison with the human-only pair): see first row of the table.

### 3. Emerging best practices for AI in model analysis

* **Rule 1:** Let the AI print sanity checks (e.g. agreement with the Phase I CSV) and keep them in the script. They caught nothing here only because the model was right, but they would catch a wrong checkpoint.
* **Rule 2:** Test AI-written analysis code on tiny synthetic inputs and compare code paths that must agree; this found the double-preprocessing bug.
* **Rule 3:** Use one shared module for model, preprocessing and device so all tools see the same input.
* **Rule 4:** State hypotheses before running them; judge them with more than one statistic (means, group sizes) before accepting the AI's wording.
* **Rule 5:** Run the code yourself and read the figures yourself; the AI's summary of numbers it did not produce is a hypothesis, not a finding.


