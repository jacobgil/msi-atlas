from msi_atlas.atlas_linear_model import AtlasLinearModel
import torch
import numpy as np

def permute_features(X, noise_dim, random_state=None):
    """
    Creates noise features by randomly selecting columns from X and permuting their values.
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape
    noise_indices = rng.choice(n_features, size=noise_dim, replace=True)
    noise = np.zeros((n_samples, noise_dim))

    for i, col_idx in enumerate(noise_indices):
        noise[:, i] = rng.permutation(X[:, col_idx])

    return noise

def feature_stability_with_noise(X, 
                                 y, 
                                 num_runs=30, 
                                 noise_dim=20, 
                                 subsample_ratio=0.8, 
                                 random_state=None):
    """
    Estimates feature stability using subsampling and permuted real features for FDR control.

    Returns:
    - stability: array of shape (n_features + noise_dim,) with selection frequencies
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape
    total_features = n_features + noise_dim
    stability = np.zeros((y.max()+1, total_features))


    all_weights = []
    balanced_accs = []
    accs = []
    for _ in range(num_runs):
        idx = rng.choice(n_samples, int(subsample_ratio * n_samples), replace=False)
        X_sub, y_sub = X[idx], y[idx]
        X_test, y_test = X[~idx], y[~idx]

        

        noise = permute_features(X_sub, noise_dim, random_state=rng)
        X_aug = np.hstack([X_sub, noise])
        X_test_aug = np.hstack([X_test, noise])


        model = AtlasLinearModel(lr=0.1, C=y.max()+1)
        model.fit(X_aug, y_sub, early_stop_acc=0.8)

        # Get balanced test accuracy
        y_pred = model.predict(torch.tensor(X_test_aug, dtype=torch.float32).cuda())

        # Get overall test accuracy
        acc = (y_pred == y_test).mean()

        class_accuracies = []
        for c in np.unique(y_test):
            mask = y_test == c
            if mask.sum() > 0:  # Only calculate if class exists in test set
                class_acc = (y_pred[mask] == y_test[mask]).mean()
                class_accuracies.append(class_acc)
        balanced_acc = np.mean(class_accuracies)
        balanced_accs.append(balanced_acc)
        accs.append(acc)


        weights = model.coef_  # shape: (total_features,)
        weights = weights.detach().cpu().numpy()
        all_weights.append(weights)
        max_noise_weight = np.max(weights[:, -noise_dim:], axis=-1)
        weight_threshold = max_noise_weight * 1.1
        selected = (weights > weight_threshold[:, None]).astype(float)
        stability += selected



    stability /= num_runs
    return stability

