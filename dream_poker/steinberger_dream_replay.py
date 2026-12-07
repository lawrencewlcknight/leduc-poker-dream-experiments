"""Compact replay for the author DREAM port (MIT, Eric Steinberger 2020).

Adapted from DREAM d2c5e31: Adv/AvrgReservoirBuffer and
CrazyBaselineQCircularBuffer. Immutable Leduc table IDs replace repeated
observations. Importance labels are positive floats, not iteration integers.
See THIRD_PARTY_NOTICES_DREAM.md for attribution and preserved source behavior.
"""
from __future__ import annotations

import numpy as np
import torch


class DreamReservoir:
    def __init__(self, capacity):
        if int(capacity) != capacity or capacity < 1:
            raise ValueError("Capacity must be a positive integer")
        self.capacity = int(capacity)
        self.ids = torch.empty(self.capacity, dtype=torch.long)
        self.targets = torch.empty((self.capacity, 3), dtype=torch.float32)
        self.weights = torch.empty(self.capacity, dtype=torch.float32)
        self.size = self.n_entries_seen = 0
        self.last_accepted_weight = None

    def __len__(self):
        return self.size

    def add(self, info_id, target, weight):
        weight = float(np.float32(weight))
        target = torch.as_tensor(target, dtype=torch.float32)
        if not np.isfinite(weight) or weight <= 0 or target.shape != (3,):
            raise ValueError("Invalid DREAM replay row")
        if not torch.isfinite(target).all() or int(info_id) < 0:
            raise ValueError("Invalid DREAM target or input ID")
        index = None
        if self.size < self.capacity:
            index = self.size
            self.size += 1
        elif np.random.random() < self.capacity / float(self.n_entries_seen):
            # Preserve the author's pre-increment denominator, including the
            # first guaranteed replacement after the buffer fills.
            index = int(np.random.randint(self.capacity))
        if index is not None:
            self.ids[index] = int(info_id)
            self.targets[index].copy_(target)
            self.weights[index] = weight
            self.last_accepted_weight = weight
        self.n_entries_seen += 1
        return index is not None

    def sample(self, batch_size, device="cpu"):
        if not self.size:
            raise ValueError("Cannot sample empty replay")
        rows = torch.randint(self.size, (int(batch_size),))
        return (self.ids[rows].to(device), self.targets[rows].to(device),
                (self.weights[rows] / self.last_accepted_weight).to(device))

    def state_dict(self):
        return dict(capacity=self.capacity, size=self.size,
                    n_entries_seen=self.n_entries_seen,
                    last_accepted_weight=self.last_accepted_weight,
                    ids=self.ids[:self.size].clone(),
                    targets=self.targets[:self.size].clone(),
                    weights=self.weights[:self.size].clone())

    def load_state_dict(self, state):
        size = state["size"]
        if (state["capacity"] != self.capacity or not isinstance(size, int)
                or not 0 <= size <= self.capacity or state["n_entries_seen"] < size):
            raise ValueError("Invalid reservoir checkpoint dimensions")
        for name, shape in (("ids", (size,)), ("targets", (size, 3)), ("weights", (size,))):
            value = state[name]
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid replay {name}")
        if size and (torch.any(state["weights"] <= 0) or torch.any(state["ids"] < 0)
                     or not np.isfinite(state["last_accepted_weight"])
                     or state["last_accepted_weight"] <= 0):
            raise ValueError("Invalid reservoir weights or IDs")
        self.size, self.n_entries_seen = size, int(state["n_entries_seen"])
        self.last_accepted_weight = state["last_accepted_weight"]
        for name in ("ids", "targets", "weights"):
            getattr(self, name)[:size].copy_(state[name].cpu())


class DreamBaselineReplay:
    """One shared player-zero-value circular replay, including collected policy."""
    FIELDS = ("ids", "actions", "rewards", "next_ids", "next_policies", "done")

    def __init__(self, capacity):
        if int(capacity) != capacity or capacity < 1:
            raise ValueError("Capacity must be a positive integer")
        self.capacity = int(capacity)
        self.ids = torch.empty(self.capacity, dtype=torch.long)
        self.actions = torch.empty(self.capacity, dtype=torch.long)
        self.rewards = torch.empty(self.capacity)
        self.next_ids = torch.empty(self.capacity, dtype=torch.long)
        self.next_policies = torch.empty((self.capacity, 3))
        self.done = torch.empty(self.capacity, dtype=torch.bool)
        self.size = self.top = self.n_entries_seen = 0

    def __len__(self):
        return self.size

    def add(self, state_id, action, reward, next_state_id, next_policy, done):
        if int(state_id) < 0 or int(action) not in (0, 1, 2):
            raise ValueError("Invalid baseline transition")
        if int(next_state_id) < -1 or bool(done) != (int(next_state_id) == -1):
            raise ValueError("Terminal transitions must use next ID -1")
        values = (int(state_id), int(action), float(reward), int(next_state_id),
                  torch.as_tensor(next_policy, dtype=torch.float32), bool(done))
        for name, value in zip(self.FIELDS, values):
            getattr(self, name)[self.top] = value
        self.size = min(self.size + 1, self.capacity)
        self.top = (self.top + 1) % self.capacity
        self.n_entries_seen += 1

    def sample(self, batch_size, device="cpu"):
        if not self.size:
            raise ValueError("Cannot sample empty baseline replay")
        rows = torch.randint(self.size, (int(batch_size),))
        return tuple(getattr(self, name)[rows].to(device) for name in self.FIELDS)

    def state_dict(self):
        return dict(capacity=self.capacity, size=self.size, top=self.top,
                    n_entries_seen=self.n_entries_seen,
                    **{name: getattr(self, name)[:self.size].clone() for name in self.FIELDS})

    def load_state_dict(self, state):
        size, top, seen = state["size"], state["top"], state["n_entries_seen"]
        if (state["capacity"] != self.capacity or size != min(seen, self.capacity)
                or not 0 <= size <= self.capacity or top != seen % self.capacity):
            raise ValueError("Invalid circular replay checkpoint")
        for name in self.FIELDS:
            expected = (size, 3) if name == "next_policies" else (size,)
            if tuple(state[name].shape) != expected or not torch.isfinite(state[name]).all():
                raise ValueError(f"Invalid baseline replay {name}")
            getattr(self, name)[:size].copy_(state[name].cpu())
        if (torch.any(self.ids[:size] < 0) or torch.any(self.actions[:size] < 0)
                or torch.any(self.actions[:size] > 2)
                or torch.any(self.next_ids[:size] < -1)
                or not torch.equal(self.done[:size], self.next_ids[:size] == -1)):
            raise ValueError("Invalid baseline replay IDs")
        self.size, self.top, self.n_entries_seen = int(size), int(top), int(seen)
