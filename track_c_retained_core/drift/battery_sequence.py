"""Leakage-safe positive-rate GRU baseline for battery trajectories."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from drift.battery_hierarchical import _posterior_scale, early_prefix_indices


class _PositiveRateGRU(nn.Module):
    def __init__(self, n_features, hidden=48):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(),
                                  nn.Linear(hidden // 2, 1))

    def forward(self, values):
        encoded, _ = self.gru(values)
        return F.softplus(self.head(encoded[:, -1]).squeeze(-1))


def _windows(cells, scaler, feature_key, window, label_scale=1.0):
    features, labels, weights = [], [], []
    for cell in cells:
        values = scaler.transform(np.asarray(cell[feature_key], float))
        count = max(1, len(values) - window + 1)
        for end in range(window - 1, len(values)):
            features.append(values[end - window + 1:end + 1])
            labels.append(float(cell["rate_per_cycle"][end]) / float(label_scale))
            weights.append(1.0 / count)
    return (np.asarray(features, np.float32), np.asarray(labels, np.float32),
            np.asarray(weights, np.float32))


class PositiveRateGRUBaseline:
    def __init__(self, window=8, hidden=48, seed=61, epochs=160,
                 patience=20, batch_size=256, learning_rate=1e-3,
                 prior_strength=0.25):
        self.window = int(window)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.prior_strength = float(prior_strength)

    def fit(self, training, validation, feature_key="X_minimal"):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_key = feature_key
        pooled = np.concatenate([np.asarray(cell[feature_key], float)
                                 for cell in training])
        self.scaler = StandardScaler().fit(pooled)
        positive_rates = np.concatenate([
            np.asarray(cell["rate_per_cycle"], float) for cell in training])
        positive_rates = positive_rates[positive_rates > 0]
        self.rate_scale = max(float(np.median(positive_rates)), 1e-6)
        train = _windows(
            training, self.scaler, feature_key, self.window, self.rate_scale)
        valid = _windows(
            validation, self.scaler, feature_key, self.window, self.rate_scale)
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(*(torch.from_numpy(value) for value in train)),
            batch_size=self.batch_size, shuffle=True, generator=generator)
        valid_tensors = tuple(torch.from_numpy(value).to(self.device)
                              for value in valid)
        self.model = _PositiveRateGRU(train[0].shape[-1], self.hidden).to(self.device)
        mean_scaled_rate = max(float(np.average(train[1], weights=train[2])), 1e-4)
        output_layer = self.model.head[-1]
        nn.init.normal_(output_layer.weight, mean=0.0, std=1e-3)
        nn.init.constant_(output_layer.bias,
                          float(np.log(np.expm1(mean_scaled_rate))))
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        best_state, best_loss, waiting = None, np.inf, 0
        for _ in range(self.epochs):
            self.model.train()
            for values, labels, weights in loader:
                values = values.to(self.device)
                labels = labels.to(self.device)
                weights = weights.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss_values = F.smooth_l1_loss(
                    self.model(values), labels, reduction="none", beta=0.5)
                loss = torch.sum(weights * loss_values) / torch.sum(weights)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                values, labels, weights = valid_tensors
                loss_values = F.smooth_l1_loss(
                    self.model(values), labels, reduction="none", beta=0.5)
                valid_loss = float((torch.sum(weights * loss_values) /
                                    torch.sum(weights)).cpu())
            if valid_loss < best_loss - 1e-8:
                best_loss = valid_loss
                best_state = copy.deepcopy(self.model.state_dict())
                waiting = 0
            else:
                waiting += 1
                if waiting >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.validation_loss = best_loss
        self.epochs_completed = _ + 1
        return self

    def _rate(self, cell):
        values = self.scaler.transform(np.asarray(cell[self.feature_key], float))
        padded = np.concatenate([
            np.repeat(values[:1], self.window - 1, axis=0), values], axis=0)
        windows = np.asarray([
            padded[index:index + self.window] for index in range(len(values))],
            np.float32)
        self.model.eval()
        rates = []
        with torch.no_grad():
            for start in range(0, len(windows), self.batch_size):
                batch = torch.from_numpy(
                    windows[start:start + self.batch_size]).to(self.device)
                rates.append(self.model(batch).cpu().numpy())
        rate = np.concatenate(rates) * self.rate_scale
        rate[0] = 0.0
        return rate

    def predict(self, cell):
        anchors = early_prefix_indices(len(cell["W"]))
        gaps = np.maximum(np.asarray(cell.get(
            "cycle_gap", np.ones(len(cell["W"]))), float), 1.0)
        rate = self._rate(cell)
        scale, info = _posterior_scale(
            rate, np.asarray(cell["W"], float), anchors, gaps,
            prior_strength=self.prior_strength)
        rate *= scale
        last = max(anchors)
        state = np.empty(len(rate), float)
        state[:last + 1] = np.asarray(cell["W"], float)[:last + 1]
        state[last + 1:] = state[last] + np.cumsum(
            rate[last + 1:] * gaps[last + 1:])
        return {
            "mean": np.maximum.accumulate(state), "rate": rate,
            "scale": scale, "scale_info": info, "anchors": anchors,
        }
