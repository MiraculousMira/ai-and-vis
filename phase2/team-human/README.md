# Methodology:

To investigate specific model behaviour GradCam was implemented (`gradcam.py`). The notebook `gradcam_exploration.ipynb` applies GradCam to test set images, including misclassified samples and correctly predicted samples. Additionaly, different GradCam layers are compared (with the last layer always providing the best results).
Additionally, `gradcam_dashboard.py` builds a basic streamlit app, where gradcams on test iamges can be explored and filtered. Additionally, a functionality to upload and edit (place rectangles or draw) was implemented. The intention behing this was to explore behaviour when previously important GradCam regions are concealed.

# Findings:

## latent KNN
The model seems to have learned clear categories (sub-clusters), since nearest neighbours of misclassifications have a lot in common. E.g. all of them are packaging or flowers. This hints to the model depending heavily on background context, layout or surface appearance.

## LIME
We were unable to produce interesing results in this context with LIME.

## Gradcam
Higher confidence scores produce a way more focused gradcam, immediately highlighting the features most important for the classification. This makes a lot of sense. For lower confidence levels important features seem all over the place and mostly nonsensical.

For chihuahua, the model mostly relies on the dogs facial features to make the classification (e.g. nose or eyes). Even a non chihuahua face (e.g. a human) are most of the time classified as a chihuahua.

For muffins, besides the obvious muffin features, the model also sees to be more likely to predict muffin when the typical muffin paper, a plate or bowl is present in the picture.

Obscuring the important GradCam regions with either rectangle or freehand drawing, often decreases confidence but due to spurious correlations (e.g. plates or muffin paper), the prediction stays the same most of the time. Adding additionally typical features for other, not predicted, class (e.g. facial features or muffin color with alot of blue circles (blueberries)) changes the prediction.

# Setup and execution

## LIME + latent KNN exploration
`pip install torch torchvision numpy pandas pillow scikit-learn matplotlib scipy lime scikit-image tqdm`

## Gradcam
`pip install pandas, torch, matplotlib, pillow, torchvision, streamlit, numpy, streamlit_drawable_canvas`

`streamlit run gradcam_dashboard.py`
