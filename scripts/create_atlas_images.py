from msi_visual.normalization import total_ion_count
from msi_atlas.annotations import get_dataset
import numpy as np
import torch
from argparse import Namespace
from pathlib import Path
import joblib
array = np.array
import os
import sys
from msi_atlas.atlas_model_xai import AtlasModelXAI
from msi_atlas.atlas import AtlasPlotter    
import pyro

path = sys.argv[1]
annotation_path = sys.argv[2]
extraction_args = eval(
    open(
        Path(path) /
        "args.txt").read())
extraction_mzs = extraction_args.mzs

paths = [(path + "\\0.npy", 1), (path + "\\2.npy", 0), (path + "\\1.npy", 2), (path + "\\3.npy", 3)]
X, y, label_encoder = get_dataset(annotation_path, 
                                  paths, subsample=5, normalization=total_ion_count)
y = np.array(y)
data = {"extraction_args": extraction_args, "X": X, "y": y, "label_encoder": label_encoder}

mzs = joblib.load("D:\\auc_mzs.joblib")
mzs_per_category = {}
categories_to_remove = []
for category, category_name in enumerate(label_encoder.classes_):
    mzs_per_category[category] = mzs["unique"][category_name] + mzs["common"][category_name]
    mzs_per_category[category] = [extraction_mzs.index(x[0]) for x in sorted(mzs_per_category[category], key=lambda x: x[1], reverse=True)]


# Instantiate and train the model
model = AtlasModelXAI()

num_runs = 10
all_weights = []

for run in range(num_runs):
    print(f"Run {run+1}/{num_runs}")
    pyro.set_rng_seed(run)

    model.fit(X, y, category_mz_priors=None, early_stop_acc=0.7, num_groups=10)
    
    # Get current weights
    weights = {
        'shared_loc': pyro.param("shared_loc").detach().clone(),
        'shared_scale': pyro.param("shared_scale").detach().clone(),
        'specific_loc': pyro.param("specific_loc").detach().clone(), 
        'specific_scale': pyro.param("specific_scale").detach().clone(),
        'category_group_logits': pyro.param("category_group_logits").detach().clone(),
        'group_logits': pyro.param("group_logits").detach().clone()
    }
    all_weights.append(weights)

# Average the weights
avg_weights = {}
for param_name in all_weights[0].keys():
    avg_weights[param_name] = sum(w[param_name] for w in all_weights) / num_runs

# Save averaged weights to disk
joblib.dump(avg_weights, "averaged_weights.joblib")


# Set the averaged weights
pyro.clear_param_store()
for param_name, param_value in avg_weights.items():
    pyro.param(param_name, param_value)

#model.fit(X, y, category_mz_priors=mzs_per_category, early_stop_acc=0.75, num_groups=10)


#for category_index in range(len(label_encoder.classes_)):
#specific_indices, shared_indices = model.get_top_mz_values_specific2(category_index, top_k=50, top_shared=10)
#print(f"Top specific m/z values: {label_encoder.inverse_transform([category_index])[0]}")
#mzs = [extraction_mzs[idx] for idx in specific_indices[:10]]
#print(mzs)

mzs = [1179.73081311, 1207.75938587, 480.30869475, 1180.73943434, 1207.78445573, 1181.74247752, 540.0534138, 865.50307848, 866.50730465, 795.51954846]
mzs += [347.04044459]
mzs += [1159.91600131]

plotter = AtlasPlotter(model, X, y, label_encoder, extraction_mzs)

dst = "plaques_new"

os.makedirs(dst, exist_ok=True)

for mz in mzs:
    np.random.seed(0)
    torch.manual_seed(0)
    plt = plotter.plot_atlas(to_explain="model", mz_example=mz)
    plt.savefig(Path(dst) / f"{mz}_model.jpg")
    plt = plotter.plot_atlas(to_explain="data", mz_example=mz)
    plt.savefig(Path(dst) / f"{mz}_data.jpg")
    print(f"Saved {mz}_model.png and {mz}_data.png")

    plt.close('all')


