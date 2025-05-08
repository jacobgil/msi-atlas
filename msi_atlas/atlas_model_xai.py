from collections import Counter
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import ClippedAdam, Adam
from pyro.poutine import trace
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
import sys
import torch
import torch.nn.functional as F

class AtlasModelXAI:
    def __init__(self, device=None, specific_weight=1, shared_weight=1, specific_l1_reg=0, shared_l1_reg=0, lr=1.0, max_ratio=10):
        pyro.clear_param_store()
        
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.guide = None
        self.svi = None
        self.specific_weight = specific_weight
        self.shared_weight  = shared_weight 
        self.specific_l1_reg = specific_l1_reg
        self.shared_l1_reg = shared_l1_reg
        self.lr = lr
        self.max_ratio = max_ratio
        
        

        
    def fit(self, X, y, category_mz_priors=None, max_steps=200000, early_stop_acc=0.75, num_groups=5):
        """Fit the model to data"""
        self.G = num_groups
        # Convert data to torch tensors
        self.X_torch = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.y_torch = torch.tensor(y, dtype=torch.long, device=self.device)
        self.N, self.D = self.X_torch.shape
        self.C = int(self.y_torch.max().item()) + 1

        # Setup priors
        pyro.clear_param_store()
        #pyro.set_rng_seed(0)
        
        prior_mean = torch.zeros(self.C, self.D, device=self.device)
        if category_mz_priors:
            for c, mz_list in category_mz_priors.items():
                prior_mean[c, mz_list] = 5.0

        # Compute class weights
        class_counts = Counter(y)
        class_weights = torch.tensor([1.0 / (1e-8 + class_counts[c]) for c in range(self.C)], 
                                   dtype=torch.float32, device=self.device)
        for c in class_counts:
            if class_counts[c] < 1:
                class_weights[c] = 0

        self.sample_weights = 10000*class_weights[self.y_torch]

        # Define model and guide
        def model(X_batch, y_batch=None):
            with pyro.plate("groups", self.G):
                shared_w = pyro.sample("shared_w", 
                    dist.Normal(torch.tensor(0.0, device=self.device), 
                              torch.tensor(3.0, device=self.device)).expand([self.D]).to_event(1))

            group_probs = pyro.sample("group_probs", 
                dist.Dirichlet(10*torch.ones(self.G, device=self.device)))


            with pyro.plate("categories", self.C):
                group_id = pyro.sample("group_id", dist.Categorical(group_probs))
                specific_w = pyro.sample("specific_w", 
                    dist.Normal(prior_mean, torch.tensor(3, device=self.device)).to_event(1))
                w = shared_w[group_id] + specific_w

                
                if self.shared_weight > 0:
                    # Encourage shared weights to dominate over specific weights
                    shared_proj = torch.matmul(torch.nn.functional.one_hot(group_id, self.G).float(), shared_w)  # [C, D]
                    specific_norms = specific_w.norm(p=2, dim=1)
                    shared_norms = shared_proj.norm(p=2, dim=1)
                    ratio = specific_norms / (shared_norms + 1e-8)
                    ratio = ratio[ratio > 1]
                    lambda_ratio = 100  # strength of regularization
                    if len(ratio) > 0:
                        pyro.factor("shared_vs_specific_penalty", -lambda_ratio * ratio.mean())

                if self.specific_l1_reg > 0:
                    specific_norms = specific_w.norm(p=1, dim=1)
                    pyro.factor("specific_l1", -self.specific_l1_reg * specific_norms)

                    shared_proj = torch.matmul(torch.nn.functional.one_hot(group_id, self.G).float(), shared_w)  # [C, D]
                    shared_norms = shared_proj.norm(p=1, dim=1)
                    pyro.factor("shared_l1", -self.specific_l1_reg * shared_norms)




            # assignment_logits = pyro.param("category_group_logits", ...)
            # assignment_probs = torch.softmax(assignment_logits, dim=-1)
            # entropy = -(assignment_probs * assignment_probs.log()).sum(dim=-1).mean()
            # pyro.factor("assignment_entropy_bonus", 10000 * entropy)


            logits = torch.matmul(X_batch, w.T)
            with pyro.plate("data", X_batch.shape[0]):
                with pyro.poutine.scale(scale=self.sample_weights):
                    pyro.sample("obs", dist.Categorical(logits=logits), obs=y_batch)

        def guide(X_batch, y_batch=None):
            shared_loc = pyro.param("shared_loc", torch.zeros(self.G, self.D, device=self.device))
            shared_scale = pyro.param("shared_scale", 2*torch.ones(self.G, self.D, device=self.device),
                                    constraint=dist.constraints.positive)
            with pyro.plate("groups", self.G):
                pyro.sample("shared_w", dist.Normal(shared_loc, shared_scale).to_event(1))

            group_logits = pyro.param("group_logits", torch.zeros(self.G, device=self.device))
            pyro.sample("group_probs", dist.Dirichlet(torch.exp(group_logits)))

            category_group_logits = pyro.param("category_group_logits", 
                torch.randn(self.C, self.G, device=self.device))
            specific_loc = pyro.param("specific_loc", torch.zeros(self.C, self.D, device=self.device))
            specific_scale = pyro.param("specific_scale", 2*torch.ones(self.C, self.D, device=self.device),
                                      constraint=dist.constraints.positive)

            with pyro.plate("categories", self.C):
                pyro.sample("group_id", dist.Categorical(logits=category_group_logits))
                pyro.sample("specific_w", dist.Normal(specific_loc, specific_scale).to_event(1))

        # Train
        optimizer = Adam({"lr": self.lr})
        svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

        for step in range(max_steps):
            loss = svi.step(self.X_torch, self.y_torch)
                        
            acc = self._compute_accuracy()
            ratio = self.monitor_specific_shared_ratio()

            assignment_logits = pyro.param("category_group_logits", ...)
            assignment_probs = torch.softmax(assignment_logits, dim=-1)
            entropy = -(assignment_probs * assignment_probs.log()).sum(dim=-1).mean()
            


            sys.stdout.write(f"\rStep {step} - Loss: {loss:.2f} - Accuracy: {acc:.4f} - Ratio: {ratio:.4f} - Entropy: {entropy:.4f}")
            sys.stdout.flush()
            
            if acc > early_stop_acc and ratio < self.max_ratio:
                break

        print(f"\nFinal Accuracy: {self._compute_accuracy():.4f}")

    def predict(self, tensor):
        if isinstance(tensor, np.ndarray):
            tensor = torch.from_numpy(tensor).to(self.device)
            
        """Helper to compute current model accuracy"""
        shared_w_mean = pyro.param("shared_loc").detach()
        specific_w_mean = pyro.param("specific_loc").detach()
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach()

        w_combined = torch.matmul(group_assignments, self.shared_weight * shared_w_mean) + specific_w_mean * self.specific_weight
        logits = torch.matmul(tensor, w_combined.T)
        predicted = torch.argmax(logits, dim=1).cpu().numpy()
        return predicted

    @property
    def coef_(self):
        shared_w_mean = pyro.param("shared_loc").detach()       # [G, D]
        specific_w_mean = pyro.param("specific_loc").detach()   # [C, D]
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach()  # [C, G]

        shared_contrib = torch.matmul(group_assignments, shared_w_mean)  # [D]

        return shared_contrib * self.shared_weight + specific_w_mean * self.specific_weight  # [D]

    def _compute_accuracy(self):
        """Helper to compute current model accuracy"""
        shared_w_mean = pyro.param("shared_loc").detach()
        specific_w_mean = pyro.param("specific_loc").detach()
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach()

        w_combined = torch.matmul(group_assignments, self.shared_weight * shared_w_mean) + specific_w_mean * self.specific_weight
        logits = torch.matmul(self.X_torch, w_combined.T)
        predicted = torch.argmax(logits, dim=1).cpu().numpy()
        y_true = self.y_torch.cpu().numpy()
        
        return accuracy_score(y_true, predicted)

    def get_category_weights(self, category_idx: int):
        """
        Returns the final combined weight vector for a given category index.

        Parameters:
            category_idx (int): Index of the category [0, ..., C-1]

        Returns:
            Tensor of shape [D] representing the weights for that category.
        """
        shared_w_mean = pyro.param("shared_loc").detach()       # [G, D]
        specific_w_mean = pyro.param("specific_loc").detach()   # [C, D]
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach()  # [C, G]

        shared_contrib = torch.matmul(group_assignments[category_idx], shared_w_mean)  # [D]
        specific_contrib = specific_w_mean[category_idx]  # [D]

        return shared_contrib * self.shared_weight + specific_contrib * self.specific_weight  # [D]

    def get_all_category_weights(self, specific_weight=1, shared_weight=1):
        """
        Returns the final combined weight matrix for all categories.

        Returns:
            Tensor of shape [C, D] where each row is the weight vector for a category.
        """
        shared_w_mean = pyro.param("shared_loc").detach()         # [G, D]
        specific_w_mean = pyro.param("specific_loc").detach()     # [C, D]
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach()  # [C, G]

        

        shared_contrib = torch.matmul(group_assignments, shared_w_mean)  # [C, D]
        return shared_contrib*shared_weight + specific_w_mean*specific_weight  # [C, D]

    def get_top_mz_values_specific(self, category_index, top_k=20, top_shared=10, epsilon=0.1, min_prob=0.95):
        """Returns top m/z indices that are specific and shared for a given category"""
        from scipy.stats import norm
        
        shared_loc = pyro.param("shared_loc").detach().cpu().numpy()
        shared_scale = pyro.param("shared_scale").detach().cpu().numpy()
        specific_loc = pyro.param("specific_loc").detach().cpu().numpy()
        specific_scale = pyro.param("specific_scale").detach().cpu().numpy()
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach().cpu().numpy()

        group_probs = group_assignments[category_index]

        shared_loc_c = (group_probs[:, None] * shared_loc).sum(axis=0)
        shared_var_c = (group_probs[:, None]**2 * shared_scale**2).sum(axis=0)
        shared_std_c = np.sqrt(shared_var_c)

        specific_loc_c = specific_loc[category_index]
        
        specific_std_c = specific_scale[category_index]

        def prob_gt_eps(mu, sigma):
            return 1 - norm.cdf(epsilon, loc=mu, scale=sigma) + norm.cdf(-epsilon, loc=mu, scale=sigma)

        prob_specific = prob_gt_eps(specific_loc_c, specific_std_c)
        prob_shared = prob_gt_eps(shared_loc_c, shared_std_c)

        specific_mask = prob_specific >= min_prob
        shared_mask = prob_shared >= min_prob

        # specific_loc_c = specific_loc_c - specific_std_c
        # shared_loc_c = shared_loc_c - shared_std_c

        top_specific_indices = np.argsort((specific_loc_c * specific_mask))[::-1]
        top_shared_indices = np.argsort((shared_loc_c * shared_mask))[::-1][:top_k]

        top_specific_indices = [i for i in top_specific_indices if specific_mask[i]]
        top_shared_indices = [i for i in top_shared_indices if shared_mask[i]]

        #print(category_index, [specific_loc_c[i] for i in top_specific_indices])
        
        if top_shared > 0:
            top_specific_indices = [i for i in top_specific_indices if i not in top_shared_indices[:top_shared]][:top_k]
        else:
            top_specific_indices = top_specific_indices[:top_k]

        return top_specific_indices, top_shared_indices

    def get_top_mz_values_specific2(self, category_index, top_k=20, top_shared=10, epsilon=0.1, min_prob=0.95):
        """Returns top m/z indices that are specific and shared for a given category"""
        from scipy.stats import norm
        
        shared_loc = pyro.param("shared_loc").detach().cpu().numpy()
        shared_scale = pyro.param("shared_scale").detach().cpu().numpy()
        specific_loc = pyro.param("specific_loc").detach().cpu().numpy()
        specific_scale = pyro.param("specific_scale").detach().cpu().numpy()
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach().cpu().numpy()

        group_probs = group_assignments[category_index]

        shared_loc_c = (group_probs[:, None] * shared_loc).sum(axis=0)
        shared_var_c = (group_probs[:, None]**2 * shared_scale**2).sum(axis=0)
        shared_std_c = np.sqrt(shared_var_c)

        specific_loc_c = specific_loc[category_index]
        specific_std_c = specific_scale[category_index]

        def prob_gt_eps(mu, sigma):
            return 1 - norm.cdf(epsilon, loc=mu, scale=sigma) + norm.cdf(-epsilon, loc=mu, scale=sigma)

        prob_specific = prob_gt_eps(specific_loc_c, specific_std_c)
        prob_shared = prob_gt_eps(shared_loc_c, shared_std_c)

        specific_mask = prob_specific >= min_prob and specific_loc_c > 0
        shared_mask = prob_shared >= min_prob and shared_loc_c > 0

        specific_loc_c = specific_loc_c - specific_std_c
        shared_loc_c = shared_loc_c - shared_std_c

        top_specific_indices = np.argsort((specific_loc_c * specific_mask))[::-1]
        top_shared_indices = np.argsort((shared_loc_c * shared_mask))[::-1][:top_k]

        top_specific_indices = [i for i in top_specific_indices if specific_mask[i]]
        top_shared_indices = [i for i in top_shared_indices if shared_mask[i]]

        top_specific_indices = [i for i in top_specific_indices if i not in top_shared_indices[:top_shared]][:top_k]

        return top_specific_indices, top_shared_indices

    def compute_uncertainty_from_scale(self):
        """
        Estimate per-class uncertainty based on the learned posterior std (scale).
        This avoids sampling, and reflects parameter uncertainty only.
        """
        specific_scale = pyro.param("specific_scale").detach()  # [C, D]
        return specific_scale
        #per_class_uncertainty = specific_scale.mean(dim=1)      # [C]
        #return per_class_uncertainty

    def compute_sampled_confusion_matrix(self, X_torch, y_torch, shared_weight=1, specific_weight=1, num_samples=20):
        """
        Computes the sampled confusion matrix and per-class uncertainty based on the
        standard deviation of predicted logits over multiple forward passes.
        """
        C = torch.unique(y_torch).numel()
        all_preds = []
        all_logits = []

        with torch.no_grad():
            shared_loc = pyro.param("shared_loc")
            shared_scale = pyro.param("shared_scale")
            specific_loc = pyro.param("specific_loc")
            specific_scale = pyro.param("specific_scale")
            group_logits = pyro.param("category_group_logits")
            group_probs = torch.softmax(group_logits, dim=-1)

            for _ in range(num_samples):
                shared_w_sample = torch.normal(shared_loc, shared_scale)
                specific_w_sample = torch.normal(specific_loc, specific_scale)
                w_combined = torch.matmul(group_probs, shared_w_sample)*shared_weight + specific_w_sample*specific_weight
                logits = torch.matmul(X_torch, w_combined.T)
                all_logits.append(logits)
                all_preds.append(torch.argmax(logits, dim=1).cpu())

        # Stack all logits and predictions
        logits_stack = torch.stack(all_logits)  # [num_samples, N, C]
        preds_stack = torch.stack(all_preds)    # [num_samples, N]

        # Compute mean confusion matrix
        matrices = np.array([confusion_matrix(y_torch.cpu().numpy(), preds_stack[i].numpy(), labels=list(range(C)))
            for i in range(num_samples)])
        
        mean_confusion = np.mean(matrices, axis=0)
        std_confusion = np.std(matrices, axis=0)
        #mean_confusion = confusion_sum / num_samples
        return mean_confusion + 2 * std_confusion

    def monitor_specific_shared_ratio(self):
        """
        Computes and returns the ratio of L2 norms of specific weights to shared weights
        for each category. This helps assess whether the model is relying too much on specific weights.
        """
        shared_w = pyro.param("shared_loc").detach()            # [G, D]
        specific_w = pyro.param("specific_loc").detach()        # [C, D]
        group_assignments = torch.softmax(pyro.param("category_group_logits"), dim=-1).detach()  # [C, G]

        shared_component = torch.matmul(group_assignments, shared_w)  # [C, D]

        specific_norm = specific_w.norm(p=2, dim=1)  # [C]
        shared_norm = shared_component.norm(p=2, dim=1)  # [C]

        ratio = specific_norm / (shared_norm + 1e-8)  # [C]

        #for c in range(len(ratio)):
        #    print(f"Category {c}: Specific/Shared norm ratio = {ratio[c].item():.3f}")

        return ratio.mean()
    
    def delta_method_uncertainty(self,
        X_input,
        shared_loc,
        shared_scale,
        specific_loc,
        specific_scale,
        category_group_logits
    ):
        """
        Computes uncertainty estimates for any input X using the Delta Method.

        Args:
            X_input: [N, D] input data
            shared_loc: [G, D] mean of shared weights
            shared_scale: [G, D] std of shared weights
            specific_loc: [C, D] mean of specific weights
            specific_scale: [C, D] std of specific weights
            category_group_logits: [C, G] unnormalized logits over group assignment

        Returns:
            entropy: [N] entropy of predictive softmax
            delta_var: [N] variance estimate from the Delta Method
            probs: [N, C] predictive class probabilities
        """
        device = shared_loc.device
        X_input = X_input.to(device)

        group_assignments = torch.softmax(category_group_logits, dim=-1)  # [C, G]

        shared_mean = torch.matmul(group_assignments, shared_loc)         # [C, D]
        shared_var = torch.matmul(group_assignments**2, shared_scale**2)  # [C, D]

        total_mean = shared_mean + specific_loc                           # [C, D]
        total_var = shared_var + specific_scale**2                        # [C, D]

        # Predictive logits mean and variance
        logits_mean = X_input @ total_mean.T       # [N, C]
        logits_var = (X_input**2) @ total_var.T    # [N, C]

        probs = F.softmax(logits_mean, dim=-1)     # [N, C]
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)     # [N]
        delta_var = torch.sum(probs * (1 - probs) * logits_var, dim=-1)   # [N]

        return entropy.cpu().numpy(), delta_var.cpu().numpy(), probs.cpu().numpy()

    def compute_data_uncertainty(self):
        return self.delta_method_uncertainty(
            X_input=self.X_torch,
            shared_loc=pyro.param("shared_loc").detach(),
            shared_scale=pyro.param("shared_scale").detach(),
            specific_loc=pyro.param("specific_loc").detach(),
            specific_scale=pyro.param("specific_scale").detach(),
            category_group_logits=pyro.param("category_group_logits").detach()
        )[1]