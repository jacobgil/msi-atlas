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
# Compute RBO scores between all pairs of categories
#from rbo import rbo
from collections import defaultdict

# Python implementation of RBO (simplified)
def rbo_score(list1, list2, p=0.9):
    import numpy as np
    s, l = sorted([list1, list2], key=len)
    s_set, l_set = set(), set()
    score, overlap = 0.0, 0
    for i, (s_item, l_item) in enumerate(zip(s, l), start=1):
        s_set.add(s_item)
        l_set.add(l_item)
        overlap += len(s_set & l_set)
        score += overlap / i * pow(p, i)
    return (1 - p) * score

def borda_aggregate(lists, max_rank=None):
    scores = defaultdict(int)
    for ranked_list in lists:
        if max_rank is None:
            max_rank = len(ranked_list)
        for rank, mz in enumerate(ranked_list[:max_rank]):
            scores[mz] += max_rank - rank
    return sorted(scores, key=scores.get, reverse=True)


def compute_average_ranks(list_of_index_lists):
    """
    Computes the average rank for each index across multiple lists.
    
    Args:
        list_of_index_lists: List of lists containing indices
        
    Returns:
        Dictionary mapping index to its average rank across all lists
    """
    rank_sums = {}
    count = {}
    
    largest_index = 0
    for indices in list_of_index_lists:
        largest_index = max(largest_index, max(indices))

    # For each list of indices
    for indices in list_of_index_lists:
        # Get rank (position) of each index
        for rank, idx in enumerate(indices):
            if idx not in rank_sums:
                rank_sums[idx] = 0
                count[idx] = 0
            rank_sums[idx] += rank
            count[idx] += 1
    
    # Compute averages
    avg_ranks = {idx: rank_sum / len(list_of_index_lists)
                for idx, rank_sum in rank_sums.items()}
    
    indices = [0] * (1000)
    for idx, rank in avg_ranks.items():
        indices[idx] = rank

    return indices



path = sys.argv[1]
annotation_path = sys.argv[2]

if len(sys.argv) < 4:
    print("add the weights output path, e.g weights.joblib")

all_weights_path = sys.argv[3]
extraction_args = eval(
    open(
        Path(path) /
        "args.txt").read())
extraction_mzs = extraction_args.mzs

paths = [(path + "\\0.npy", 1), (path + "\\2.npy", 0), (path + "\\1.npy", 2), (path + "\\3.npy", 3)]
X, y, slide_labels, label_encoder = get_dataset(annotation_path, 
                                  paths, subsample=1, normalization=total_ion_count)
y = np.array(y)
data = {"extraction_args": extraction_args, "X": X, "y": y, "label_encoder": label_encoder}

# mzs = joblib.load("D:\\msi_atlas\\auc_mzs.joblib")
# mzs_per_category = {}
# categories_to_remove = []
# for category, category_name in enumerate(label_encoder.classes_):
#     mzs_per_category[category] = mzs["unique"][category_name] + mzs["common"][category_name]
#     mzs_per_category[category] = [extraction_mzs.index(x[0]) for x in sorted(mzs_per_category[category], key=lambda x: x[1], reverse=True)]


# Instantiate and train the model
model = AtlasModelXAI()

num_runs = 10 # number of models to generate
all_weights = []
normalized_cms = []

all_specific_indices = defaultdict(list)
all_shared_indices = defaultdict(list)

for run in range(num_runs):
    print(f"Run {run+1}/{num_runs}")
    pyro.set_rng_seed(run)

    model.fit(X, y, category_mz_priors=None, early_stop_acc=0.75, num_groups=10)
    

    cm = model.compute_sampled_confusion_matrix(
        torch.from_numpy(X).cuda(), 
        torch.from_numpy(y).cuda(), 
        shared_weight=1,
        specific_weight=1,
        num_samples=100
    )
    normalized_cm = cm / cm.sum(axis=1, keepdims=True)
    normalized_cms.append(normalized_cm)

    for category, category_name in enumerate(label_encoder.classes_):
        top_mz_values_specific, top_shared_indices = model.get_top_mz_values_specific(category, top_k=50, top_shared=50)
        all_specific_indices[category].append(top_mz_values_specific)
        all_shared_indices[category].append(top_shared_indices)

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

normalized_cm = np.max(normalized_cms, axis=0)


avg_ranks = {}
for category in all_specific_indices.keys():
    avg_ranks[category] = borda_aggregate(all_specific_indices[category])


rbo_scores = {}
categories = list(avg_ranks.keys())

for i in range(len(categories)):
    for j in range(i+1, len(categories)):
        cat1, cat2 = categories[i], categories[j]
        
        # Convert ranks to lists, taking top 1000 indices
        ranks1 = avg_ranks[cat1]
        ranks2 = avg_ranks[cat2]
        
        # Compute RBO score
        #rbo_score = rbo.RankingSimilarity(ranks1, ranks2).rbo()
        # Store the score
        rbo_scores[(cat1, cat2)] = len(set(ranks1[:50]).intersection(set(ranks2[:50])))

# Save RBO scores to disk
joblib.dump({"rbo_scores": rbo_scores, "normalized_cm": normalized_cm}, "rbo_scores.joblib")


# Average the weights
avg_weights = {}
for param_name in all_weights[0].keys():
    avg_weights[param_name] = sum(w[param_name] for w in all_weights) / num_runs

# Save averaged weights to disk
joblib.dump(avg_weights, "averaged_weights.joblib")
joblib.dump(all_weights, all_weights_path)

# Set the averaged weights
pyro.clear_param_store()
for param_name, param_value in avg_weights.items():
    pyro.param(param_name, param_value)

#model.fit(X, y, category_mz_priors=mzs_per_category, early_stop_acc=0.75, num_groups=10)


mzs = [347.04044459]
mzs += [1179.73081311, 1207.75938587, 480.30869475, 1180.73943434, 1207.78445573]
mzs += [1181.74247752, 540.0534138, 865.50307848, 866.50730465, 795.51954846, 1159.91600131]
mzs += [866.50730465]

plotter = AtlasPlotter(model, normalized_cm, X, y, label_encoder, extraction_mzs, fontsize=150, yoffset=30)


#dst = "Bayes-PCUMAP-landscapes" #destination folder
dst = "mouse_specific"

os.makedirs(dst, exist_ok=True)

for mz in mzs:
    np.random.seed(13) # was 1
    torch.manual_seed(13) # was 0
    plt = plotter.plot_atlas(to_explain="model", mz_example=mz)
    plt.savefig(Path(dst) / f"{mz}_model.jpg", bbox_inches='tight')
    plt = plotter.plot_atlas(to_explain="data", mz_example=mz)
    plt.savefig(Path(dst) / f"{mz}_data.jpg", bbox_inches='tight')
    print(f"Saved {mz}_model.png and {mz}_data.png")

    plt.close('all')