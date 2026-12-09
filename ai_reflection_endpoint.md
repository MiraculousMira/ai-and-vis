# AI-Assisted Reflection: Phase II (AI4VIS)

**Team Name:** semi motivated team  
**AI Users:**

* k11905022, Felix Aschenbrenner
* k12213283, Michael Schöpf

---

## Phase II – Initial pipeline suggested by Claude

Working with Claude during Phase II was quite convenient, especially when planning more advanced analyses and implementing them. Based on our Phase I results and the instructors' feedback, we first asked Claude to suggest possible directions for further investigation. This resulted in a series of ideas covering probability analysis, image perturbations, explainability methods, feature representations, and an interactive dashboard.

We decided to focus primarily on analysing prediction probabilities, as this was explicitly recommended in the feedback. Afterwards, we used our existing model.pth checkpoint and evaluation CSV as the starting point and implemented the suggested analyses step by step. Similar to Phase I, quite a lot of reprompting, debugging, and refining was necessary to get everything working correctly.

---

## 1. Important Prompts and Their Analytical Impact

The following table documents the main prompts that influenced our Phase II work, the suggestions provided by Claude, and how we used them.

| Task / Goal | Important Prompt | AI Suggestion | Our Decision and Reasoning |
|---|---|---|---|
| Planning Phase II | "I need your help with planning this. We are now in Part II as the AI-aided team. Here is our feedback from Phase I. Can you suggest what to make now in Phase II as the AI-aided team? We use the muffin and chihuahua dataset and a ResNet-50 trained for 3 epochs." | Claude proposed probability analysis, hypothesis testing, representation analysis, comparison of explainability methods, and an interactive Streamlit/Plotly dashboard. It also identified inconsistencies in our Phase I implementation. | **Accepted and expanded.** We used the instructors' recommendation to analyse probabilities as the central direction of Phase II. The additional suggestions helped us identify possible ways to investigate model confidence and behaviour. |
| Selecting the model and data | "I think you can use model.pth for now and look at the CSV." | Claude proposed a consistent analysis pipeline based on the existing checkpoint and CSV, including scripts `p2_01` to `p2_06` and `dashboard.py`. Its initial CSV analysis indicated that all misclassified images were within the borderline probability range. | **Accepted with verification.** We used the existing checkpoint and CSV as the basis for the analysis. However, the generated code and interpretations had to be tested locally because Claude could not directly inspect our complete image environment. |
| Investigating model confidence | "Suggest how we can analyse the prediction probabilities instead of only looking at classification errors." | Claude suggested examining the distribution of muffin probabilities, identifying borderline predictions, and comparing confidence with image characteristics. | **Accepted.** This direction allowed us to investigate uncertain predictions, including images that were classified correctly but with low confidence, rather than considering only misclassifications. |
| Investigating visual characteristics | "How can we test whether the model relies more on colour and texture than on object shape?" | Claude proposed image perturbation experiments, including grayscale conversion, blur, brightness modifications, and resolution reduction. | **Modified.** We used the suggestions as experimental directions but evaluated the results using both average probability changes and prediction flip rates. This was important because average changes alone could hide individual images whose predictions changed substantially. |
| Developing the analysis and dashboard | "Help us implement the Phase II analysis using our existing model and create an interactive dashboard to explore the results." | Claude generated analysis scripts and a dashboard implementation, including visualizations and image-level exploration. | **Accepted after debugging.** We used the generated implementation as a starting point, but had to adapt parts of the code to our local environment, installed library versions, and actual dataset structure. |



---
## 2. Key Analytical Decisions & AI Impact

+ Moving Beyond Classification Errors: Claude suggested analysing prediction probabilities instead of looking exclusively at correctly and incorrectly classified images. This was particularly interesting because it allowed us to investigate borderline predictions and correctly classified images where the model was still uncertain. We adopted this direction as the main focus of our Phase II analysis, following the instructors' feedback.
+ Investigating Visual Characteristics: Claude proposed testing whether the model relies more on colour and texture than on object shape. Suggested experiments included grayscale conversion, blurring, brightness changes, and resolution reduction. We used these suggestions as a starting point to investigate how image transformations influence prediction confidence and whether they cause the model to change its predicted class.
+ Expanding the Visualization: Claude suggested combining prediction probabilities, image metadata, model explanations, and image-level exploration in an interactive dashboard. We used this as inspiration for our Phase II visualization, aiming to make the analysis more interactive and easier to explore.
+ Identifying Existing Code Issues: While reviewing our Phase I implementation, Claude also pointed out several inconsistencies, such as different model checkpoints being used across scripts, missing model.eval() calls in LIME, and incorrect probability handling. These suggestions helped us identify potential problems in our existing pipeline before building further analyses on top of it.

## 3. Observed AI Failure Patterns & Limitations

**Library and API Incompatibilities:** Some generated code relied on incorrect assumptions about library APIs. For example, the Grad-CAM implementation contained an incorrect forward hook, a LIME function used an unsupported argument, and some pandas operations behaved differently with our installed version. These issues required debugging and reprompting.

**Preprocessing Inconsistencies:** An initial version of the perturbation and explainability scripts applied resizing and cropping a second time to images that had already been preprocessed. This could have resulted in analysing different image inputs than those originally classified by the model. We identified and corrected this by comparing the preprocessing paths.

**Environment Blindness:** Claude could not directly access our complete local image dataset or reproduce our environment. Consequently, some initial implementations were tested using synthetic images rather than actual dataset images. Additional adjustments were also necessary to support Apple Silicon MPS and to resolve conflicts between our environments.

**Overinterpretation of Results:** AI sometimes suggested conclusions that were not fully supported by the actual results. For example, an initial interpretation suggested that colour had only a weak influence based on average probability changes. However, color transformations could still change the predicted class for individual borderline images. We therefore learned to verify interpretations using multiple measurements instead of accepting the first explanation.

## Emerging Best Practices for Using AI in Model Analysis

Based on our experience, we identified several practices that made AI-assisted development and analysis more reliable.

### Rule 1: Always include sanity checks

We learned to ask Claude to include explicit sanity checks in generated scripts.
For example, predictions should be compared against our existing evaluation CSV to verify that the correct model checkpoint and preprocessing pipeline are being used.

### Rule 2: Test generated code on small examples first

Instead of immediately running computationally expensive experiments on the complete dataset, one should test it on a small subset.

### Rule 3: Maintain one shared model and preprocessing pipeline

Different analysis scripts should use the same model checkpoint, image preprocessing, and device configuration. A shared module reduces inconsistencies and makes results easier to compare across experiments.

### Rule 4: Independently validate AI-generated interpretations

Generated interpretations should be checked against the actual data, visualizations, and experimental outcomes.
When a conclusion was not supported by the results, we removed or modified it.

### Rule 5: Use AI as an assistant rather than an authority

Claude was particularly useful for suggesting analytical directions, generating initial code structures, identifying potential implementation issues, and helping us explore alternative visualizations.
However, the final analytical decisions and interpretations remained our responsibility.
The most effective workflow was therefore iterative: ask AI for a suggestion, implement it, test it, inspect the results, and refine the approach.

---

## 4. Overall Reflection

Our experience during Phase II demonstrated that Generative AI can significantly accelerate exploratory data analysis and visualization development.
Claude helped us move beyond basic classification accuracy and error analysis towards a broader investigation of model confidence, image characteristics, and prediction behaviour.
One particularly valuable contribution was the suggestion to analyse prediction probabilities instead of focusing exclusively on misclassified images. This provided a more nuanced perspective on model behaviour and aligned directly with the feedback received from our instructors.

At the same time, our experience highlighted several limitations of AI-assisted development. Generated code sometimes contained incorrect library assumptions, preprocessing inconsistencies, and analytical interpretations that were not sufficiently supported by the data.
We therefore learned that the main benefit of AI is not that it automatically produces correct analyses, but that it can accelerate the process of developing and testing analytical ideas.

**Our main takeaway is that AI is most effective when combined with human verification, critical evaluation, and an iterative experimental workflow.**