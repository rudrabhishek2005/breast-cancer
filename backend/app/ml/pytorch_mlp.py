"""
PyTorch Tabular MLP estimator compatible with scikit-learn API for HyperBench AI.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

class TabularMLPNet(nn.Module):
    """Feedforward network with Linear, LayerNorm, ReLU, Dropout."""
    def __init__(self, in_features: int, hidden_dim1: int, hidden_dim2: int, out_features: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.LayerNorm(hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, out_features)
        )

    def forward(self, x):
        return self.net(x)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible PyTorch MLP Classifier."""
    def __init__(
        self,
        hidden_dim1: int = 64,
        hidden_dim2: int = 32,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        epochs: int = 30,
        random_state: int = 42
    ):
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        
        self.model_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        # Convert to tensors
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)

        dataset = TensorDataset(X_t, y_t)
        batch_sz = max(2, min(self.batch_size, len(dataset)))
        loader = DataLoader(dataset, batch_size=batch_sz, shuffle=True, drop_last=False)

        # Build network
        out_dim = 2 if self.n_classes_ <= 2 else self.n_classes_
        self.model_ = TabularMLPNet(
            in_features=self.n_features_in_,
            hidden_dim1=self.hidden_dim1,
            hidden_dim2=self.hidden_dim2,
            out_features=out_dim,
            dropout=self.dropout
        )
        self.model_.train()

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        for _ in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model_(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        return self

    def predict_proba(self, X):
        self.model_.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model_(X_t)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return self.classes_[indices]


class PyTorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible PyTorch MLP Regressor."""
    def __init__(
        self,
        hidden_dim1: int = 64,
        hidden_dim2: int = 32,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        epochs: int = 30,
        random_state: int = 42
    ):
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        
        self.model_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.n_features_in_ = X.shape[1]
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

        dataset = TensorDataset(X_t, y_t)
        batch_sz = max(2, min(self.batch_size, len(dataset)))
        loader = DataLoader(dataset, batch_size=batch_sz, shuffle=True, drop_last=False)

        self.model_ = TabularMLPNet(
            in_features=self.n_features_in_,
            hidden_dim1=self.hidden_dim1,
            hidden_dim2=self.hidden_dim2,
            out_features=1,
            dropout=self.dropout
        )
        self.model_.train()

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        for _ in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model_(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        return self

    def predict(self, X):
        self.model_.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            preds = self.model_(X_t).squeeze(1).numpy()
        return preds
