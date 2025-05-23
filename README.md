![Logo](images/logo.png)

# Mass spectrometry imaging and explainable machine learning uncover the brain's lipid landscapes

- 🔍 Explainability tools for visualizing annotated regions in MSI
- 🗺️ Tools for mapping m/z values associated with region categories using ML

![Example](images/example.png)


# Usage examples


## Drawing an atlas with a white background - no selected m/z's


For extracted spectra X (shape number of points x number of m/z's) and it's labels y, the next snippet draws the atlas.
- label_encoder is expected to be a [Scikit-learn LabelEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.LabelEncoder.html) object. extraction_mzs is the m/z value associated with every feature in X.
- normalized_cm is expected to be a confusion matrix with measured confusions between categories. It's shape is N x N where N is the number of categories.

```python
from msi_atlas.atlas import AtlasPlotter
np.random.seed(13) # was 1
torch.manual_seed(13) # was 0

plotter = AtlasPlotter(normalized_cm=normalized_cm, X=X, y=y, label_encoder=label_encoder, extraction_mzs=extraction_mzs, fontsize=120, yoffset=15, legend=True)
plt = plotter.plot_atlas(mz=None)
```


*To remove edges, pass normalized_cm=None*


## Drawing an atlas for highlighting m/z's
pass mz=480.30, or a list of m/z's: mz=[480.3011, 360.3045]





# Mapping m/z regions for categories: Comming soon

This returns, for each category, the number of times an m/z is selected among 'num_runs' models.
```python
from msi_atlas.mapping import feature_stability_with_noise

selection_frequencies = feature_stability_with_noise(X, 
                                 y, 
                                 num_runs=100, 
                                 noise_dim=50, 
                                 subsample_ratio=0.5, 
                                 random_state=None):
```
