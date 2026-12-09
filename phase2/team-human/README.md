# Findings:

## latent KNN
The model seems to have learned clear categories (sub-clusters), since nearest neighbours of misclassifications have a lot in common. E.g. all of them are packaging or flowers. This hints to the model depending heavily on background context, layout or surface appearance.

## LIME
We were unable to produce interesing results in this context with LIME.

## Gradcam
Higher confidence scores produce a way more focused gradcam, immediately highlighting the features most important for the classification. This makes a lot of sense. For lower confidence levels important features seem all over the place and mostly nonsensical.

For chihuahua, the model mostly relies on the dogs facial features to make the classification (e.g. nose or eyes). Even a non chihuahua face (e.g. a human) are most of the time classified as a chihuahua.

For muffins, besides the obvious muffin features, the model also sees to be more likely to predict muffin when the typical muffin paper, a plate or bowl is present in the picture.

# Setup and execution

## LIME + latent KNN exploration
`pip install torch torchvision numpy pandas pillow scikit-learn matplotlib scipy lime scikit-image tqdm`

## Gradcam
`pip install pandas, torch, matplotlib, pillow, torchvision, streamlit, numpy, streamlit_drawable_canvas`

`streamlit run gradcam_dashboard.py`
