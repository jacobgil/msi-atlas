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
from sklearn.base import BaseEstimator

class AtlasLinearModel(BaseEstimator):
    def __init__(self, device=None, lr=1.0, C=0):
        super().__init__()
        pyro.clear_param_store()
        
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.guide = None
        self.svi = None
        self.lr = lr

        assert(C > 0)
        self.C = C
        
    def fit(self, X, y, category_mz_priors=None, max_steps=200000, early_stop_acc=0.75):
        """Fit the model to data"""
        # Convert data to torch tensors
        X_torch = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_torch = torch.tensor(y, dtype=torch.long, device=self.device)
        N, D = X_torch.shape

        # Setup priors
        pyro.clear_param_store()
        
        prior_mean = torch.zeros(self.C, D, device=self.device)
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

        sample_weights = 10000*class_weights[y_torch]

        # Define model and guide
        def model(X_batch, y_batch=None):
            with pyro.plate("categories", self.C):
                w = pyro.sample("w", 
                    dist.Normal(prior_mean, torch.tensor(3.0, device=self.device)).to_event(1))

            logits = torch.matmul(X_torch, w.T)
            with pyro.plate("data", X_batch.shape[0]):
                with pyro.poutine.scale(scale=sample_weights):
                    pyro.sample("obs", dist.Categorical(logits=logits), obs=y_torch)

        def guide(X_batch, y_batch=None):
            N, D = X_batch.shape

            w_loc = pyro.param("w_loc", torch.zeros(self.C, D, device=self.device))
            w_scale = pyro.param("w_scale", 2*torch.ones(self.C, D, device=self.device),
                                constraint=dist.constraints.positive)

            with pyro.plate("categories", self.C):
                pyro.sample("w", dist.Normal(w_loc, w_scale).to_event(1))

        # Train
        optimizer = Adam({"lr": self.lr})
        svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

        for step in range(max_steps):
            loss = svi.step(X, y)
                        
            acc, balanced_acc = self._compute_accuracy(X_torch, y_torch)

            sys.stdout.write(f"\rStep {step} - Loss: {loss:.2f} - Accuracy: {acc:.4f} - Balanced Accuracy: {balanced_acc:.4f}")
            sys.stdout.flush()
            
            if acc > early_stop_acc:
                break

        print(f"\nFinal Accuracy: {self._compute_accuracy(X_torch, y_torch)[0]:.4f}")

    def predict(self, tensor):
        if isinstance(tensor, np.ndarray):
            tensor = torch.from_numpy(tensor).to(self.device)
            
        """Helper to compute current model accuracy"""
        w_mean = pyro.param("w_loc").detach()
        logits = torch.matmul(tensor, w_mean.T)
        predicted = torch.argmax(logits, dim=1).cpu().numpy()
        return predicted

    @property
    def coef_(self):
        return pyro.param("w_loc").detach()

    def _compute_accuracy(self, X, y):
        """Helper to compute current model accuracy"""
        w_mean = pyro.param("w_loc").detach()
        logits = torch.matmul(X, w_mean.T)
        predicted = torch.argmax(logits, dim=1).cpu().numpy()
        y_true = y.cpu().numpy()
        
        return accuracy_score(y_true, predicted), balanced_accuracy_score(y_true, predicted)

    def compute_sampled_confusion_matrix(self, X_torch, y_torch, num_samples=20):
        """
        Computes the sampled confusion matrix and per-class uncertainty based on the
        standard deviation of predicted logits over multiple forward passes.
        """
        all_preds = []
        all_logits = []

        with torch.no_grad():
            w_mean = pyro.param("w_loc").detach()
            w_scale = pyro.param("w_scale").detach()

            for _ in range(num_samples):
                sample = torch.normal(w_mean, w_scale)
                logits = torch.matmul(X_torch, sample.T)
                logits = logits.cpu().numpy()
                
                all_logits.append(logits)
                all_preds.append(np.argmax(logits, axis=1))

        # Stack all logits and predictions
        logits_stack = np.array(all_logits)  # [num_samples, N, C]
        preds_stack = np.array(all_preds)    # [num_samples, N]

        # Compute mean confusion matrix
        matrices = np.array([confusion_matrix(y_torch.cpu().numpy(), preds_stack[i], labels=list(range(self.C)))
            for i in range(num_samples)])
        
        mean_confusion = np.mean(matrices, axis=0)
        std_confusion = np.std(matrices, axis=0)
        return mean_confusion + 2 * std_confusion
