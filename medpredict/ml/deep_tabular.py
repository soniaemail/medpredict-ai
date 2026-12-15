"""scikit-learn compatible PyTorch classifier for tabular clinical data.

Residual MLP with BatchNorm + dropout, weighted BCE for class imbalance, AdamW,
cosine schedule and early stopping on a validation split.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=(128, 64), dropout=0.2, epochs=60, lr=1e-3, batch_size=256,
                 pos_weight=1.0, patience=8, random_state=42):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.pos_weight = pos_weight
        self.patience = patience
        self.random_state = random_state

    def _build(self, n_in: int):
        import torch.nn as nn

        layers: list[nn.Module] = []
        prev = n_in
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        import torch

        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        xtr, xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=self.random_state)
        self.model_ = self._build(X.shape[1])
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(self.pos_weight)))
        xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr)
        xv, yv = torch.from_numpy(xva), torch.from_numpy(yva)
        best, best_state, wait = np.inf, None, 0
        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), self.batch_size):
                idx = perm[i : i + self.batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model_(xt[idx]).squeeze(1), yt[idx])
                loss.backward()
                opt.step()
            sched.step()
            self.model_.eval()
            with torch.no_grad():
                val = float(loss_fn(self.model_(xv).squeeze(1), yv))
            if val < best - 1e-4:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X):
        import torch

        with torch.no_grad():
            logits = self.model_(torch.from_numpy(np.asarray(X, dtype=np.float32))).squeeze(1)
            p = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
