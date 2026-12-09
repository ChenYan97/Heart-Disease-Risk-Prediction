"""
hd_nn.py — the CairTinyNN neural network used inside Diagnostic Agent B
=========================================================================
Two classes with the SAME architecture (n_features -> 16 -> 8 -> 1, ReLU, sigmoid output):

  SklearnCairTinyNN  the notebook's PyTorch model wrapped as a scikit-learn classifier.
                     Used for TRAINING only (needs PyTorch, which Colab already has).
                     PyTorch is imported lazily inside fit(), so importing this module never needs it.

  NumpyCairTinyNN    an inference-only twin that holds the trained weights as plain NumPy arrays.
                     train_and_save.py converts the trained network into this class before saving,
                     so the deployed Streamlit app does NOT need PyTorch at all
                     (smaller install, faster start-up, works on free hosting).
                     The conversion is verified numerically at training time.

These classes live in their own module (not in the training script) on purpose: a saved model can
only be loaded by code that can import the classes it was saved with.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _as_array(X) -> np.ndarray:
    return X.values if hasattr(X, "values") else np.asarray(X)


class SklearnCairTinyNN(ClassifierMixin, BaseEstimator):
    """The notebook's CairTinyNN (PyTorch) as a scikit-learn classifier — training only.

    Same hyper-parameters as the notebook (epochs=50, batch_size=32, lr=5e-4, AdamW, BCE loss,
    drop_last=True). `random_state` is an optional addition (default None = unseeded, as in the
    notebook) so a deployed model can be retrained reproducibly."""

    def __init__(self, input_dim=13, epochs=50, batch_size=32, lr=5e-4, random_state=None):
        self.input_dim = input_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.model = None
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 1),
        )
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr)

        X_np, y_np = _as_array(X), _as_array(y)
        dataset = TensorDataset(torch.tensor(X_np, dtype=torch.float32),
                                torch.tensor(y_np, dtype=torch.float32).unsqueeze(1))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)

        self.model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        import torch
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions.")
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(_as_array(X), dtype=torch.float32))
            probs = torch.sigmoid(logits).numpy().flatten()
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def to_numpy(self) -> "NumpyCairTinyNN":
        """Freeze the trained network into the torch-free inference twin."""
        import torch.nn as nn
        if self.model is None:
            raise ValueError("Model must be fitted before conversion.")
        linears = [m for m in self.model if isinstance(m, nn.Linear)]
        return NumpyCairTinyNN(
            weights=[l.weight.detach().cpu().numpy().astype(np.float32) for l in linears],
            biases=[l.bias.detach().cpu().numpy().astype(np.float32) for l in linears],
        )


class NumpyCairTinyNN(ClassifierMixin, BaseEstimator):
    """Inference-only CairTinyNN: forward pass in plain NumPy (no PyTorch needed)."""

    def __init__(self, weights=None, biases=None):
        self.weights = weights
        self.biases = biases
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):  # pragma: no cover
        raise NotImplementedError("NumpyCairTinyNN is inference-only; train SklearnCairTinyNN instead.")

    def predict_proba(self, X):
        h = _as_array(X).astype(np.float32)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < last:
                h = np.maximum(h, 0.0)                      # ReLU
        probs = (1.0 / (1.0 + np.exp(-h))).astype(np.float64).ravel()   # sigmoid
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
