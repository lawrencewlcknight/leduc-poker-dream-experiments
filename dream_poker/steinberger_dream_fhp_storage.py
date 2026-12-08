"""Compact DREAM replay and immutable historical-policy prefixes for thesis FHP.

Reservoir/critic semantics follow Eric Steinberger's MIT-licensed DREAM
d2c5e31; see THIRD_PARTY_NOTICES_DREAM_FHP.md. Physical storage adapts this
project's SD-CFR archive. DREAM importance labels are positive floating values,
not monotone iteration integers. Native FHP SINGLE plays its first model as
uniform; its weights are nevertheless retained losslessly with the full archive.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch


ARCHIVE_FORMAT = "steinberger_dream_fhp_linear_archive_v1"
REPLAY_FORMAT = "steinberger_dream_fhp_compact_replay_v1"
BASELINE_REPLAY_FORMAT = "steinberger_dream_fhp_circular_replay_v1"
AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _capacity(value):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError("Replay capacity must be a positive integer")
    return int(value)


def _record(value):
    if not isinstance(value, (int, np.integer)) or not 0 <= int(value) < 2**64:
        raise ValueError("Compact state record must fit uint64")
    return np.uint64(value)


class ReplayBatch(NamedTuple):
    records: np.ndarray
    targets: torch.Tensor
    loss_weights: torch.Tensor


class CompactAdvantageReplay:
    """24 bytes/row: observable uint64, three float32 regrets, float32 weight.

    The last accepted importance label is saved separately. It need not be
    an integer, at least one, monotone, or the maximum retained label.
    Arrays grow lazily and checkpoint payloads borrow only occupied views.
    """
    bytes_per_record = 24
    FIELDS = {"records": ((), np.uint64), "targets": ((3,), np.float32),
              "weights": ((), np.float32)}

    def __init__(self, capacity=3_333_333, rng=None):
        self.capacity = _capacity(capacity)
        self.rng = np.random.RandomState() if rng is None else rng
        self.size = self.n_entries_seen = self._allocated = 0
        self.last_accepted_weight = None
        for name, (tail, dtype) in self.FIELDS.items():
            setattr(self, name, np.empty((0, *tail), dtype=dtype))

    def __len__(self):
        return self.size

    def _grow(self):
        count = min(self.capacity, max(1024, 2 * self._allocated))
        for name, (tail, dtype) in self.FIELDS.items():
            array = np.empty((count, *tail), dtype=dtype)
            array[:self.size] = getattr(self, name)[:self.size]
            setattr(self, name, array)
        self._allocated = count

    def add(self, record, target, weight):
        record = _record(record)
        target = np.asarray(target, dtype=np.float32)
        weight = float(np.float32(weight))
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Regret targets must contain three finite entries")
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Importance labels must be positive finite float32 values")
        index = None
        if self.size < self.capacity:
            if self.size == self._allocated:
                self._grow()
            index = self.size
            self.size += 1
        elif self.rng.random_sample() < self.capacity / float(self.n_entries_seen):
            index = int(self.rng.randint(self.capacity))
        if index is not None:
            self.records[index], self.targets[index], self.weights[index] = record, target, weight
            self.last_accepted_weight = weight
        self.n_entries_seen += 1
        return index is not None

    def sample(self, batch_size, generator, device="cpu"):
        if not self.size or _capacity(batch_size) != batch_size:
            raise ValueError("Sampling requires nonempty replay and a positive batch")
        indices = torch.randint(self.size, (int(batch_size),), generator=generator).numpy()
        return ReplayBatch(self.records[indices], torch.as_tensor(self.targets[indices], device=device),
            torch.as_tensor(self.weights[indices] / np.float32(self.last_accepted_weight), device=device))

    def state_dict(self):
        return dict(format=REPLAY_FORMAT, capacity=self.capacity, size=self.size,
            n_entries_seen=self.n_entries_seen, last_accepted_weight=self.last_accepted_weight,
            **{name: getattr(self, name)[:self.size] for name in self.FIELDS})

    def load_state_dict(self, state):
        if state.get("format") != REPLAY_FORMAT or state.get("capacity") != self.capacity:
            raise ValueError("Replay format/capacity differs from checkpoint")
        size, seen = state.get("size"), state.get("n_entries_seen")
        if (not isinstance(size, int) or not isinstance(seen, int) or seen < 0
                or size != min(seen, self.capacity)):
            raise ValueError("Invalid replay stream counters")
        for name, (tail, dtype) in self.FIELDS.items():
            array = state.get(name)
            if (not isinstance(array, np.ndarray) or array.shape != (size, *tail)
                    or array.dtype != np.dtype(dtype) or not np.isfinite(array).all()):
                raise ValueError(f"Invalid replay {name} shape, dtype or values")
        last = state.get("last_accepted_weight")
        if size:
            if (last is None or not np.isfinite(last) or last <= 0 or np.any(state["weights"] <= 0)
                    or not np.any(state["weights"] == np.float32(last))):
                raise ValueError("Invalid last accepted importance denominator")
        elif last is not None:
            raise ValueError("An empty reservoir has no accepted weight")
        for name in self.FIELDS:
            setattr(self, name, state[name].copy())
        self.size, self.n_entries_seen, self._allocated = size, seen, size
        self.last_accepted_weight = last


class BaselineBatch(NamedTuple):
    records: np.ndarray
    actions: torch.Tensor
    rewards: torch.Tensor
    next_records: np.ndarray
    next_policies: torch.Tensor
    done: torch.Tensor


class CompactBaselineReplay:
    """34 bytes/row, shared P0-value circular replay within each logical actor.

    Terminal next records use zero and are never decoded. The collected next
    strategy is retained, rather than recomputed from a future regret model.
    """
    bytes_per_record = 34
    FIELDS = {"records": ((), np.uint64), "actions": ((), np.uint8),
              "rewards": ((), np.float32), "next_records": ((), np.uint64),
              "next_policies": ((3,), np.float32), "done": ((), np.bool_)}

    def __init__(self, capacity=200_000):
        self.capacity = _capacity(capacity)
        self.size = self.top = self.n_entries_seen = self._allocated = 0
        for name, (tail, dtype) in self.FIELDS.items():
            setattr(self, name, np.empty((0, *tail), dtype=dtype))

    def __len__(self):
        return self.size

    def _grow(self):
        count = min(self.capacity, max(1024, 2 * self._allocated))
        for name, (tail, dtype) in self.FIELDS.items():
            array = np.empty((count, *tail), dtype=dtype)
            array[:self.size] = getattr(self, name)[:self.size]
            setattr(self, name, array)
        self._allocated = count

    def add(self, record, action, reward, next_record, next_policy, done):
        record, next_record = _record(record), _record(next_record)
        policy = np.asarray(next_policy, dtype=np.float32)
        reward = np.float32(reward)
        if (not isinstance(action, (int, np.integer)) or int(action) not in (0, 1, 2)
                or policy.shape != (3,) or not np.isfinite(policy).all()
                or np.any(policy < 0) or not np.isfinite(reward)):
            raise ValueError("Invalid baseline transition")
        if done:
            if next_record != 0 or np.any(policy != 0):
                raise ValueError("Terminal transitions require zero next record and policy")
        elif not np.isclose(policy.sum(), 1., atol=1e-6):
            raise ValueError("Nonterminal next strategy must sum to one")
        if self.size == self._allocated and self.size < self.capacity:
            self._grow()
        values = (record, action, reward, next_record, policy, bool(done))
        for name, value in zip(self.FIELDS, values):
            getattr(self, name)[self.top] = value
        self.size = min(self.size + 1, self.capacity)
        self.top = (self.top + 1) % self.capacity
        self.n_entries_seen += 1

    def sample(self, batch_size, generator, device="cpu"):
        if not self.size:
            raise ValueError("Cannot sample empty baseline replay")
        rows = torch.randint(self.size, (_capacity(batch_size),), generator=generator).numpy()
        return BaselineBatch(self.records[rows], torch.as_tensor(self.actions[rows].astype(np.int64), device=device),
            torch.as_tensor(self.rewards[rows], device=device), self.next_records[rows],
            torch.as_tensor(self.next_policies[rows], device=device), torch.as_tensor(self.done[rows], device=device))

    def state_dict(self):
        return dict(format=BASELINE_REPLAY_FORMAT, capacity=self.capacity, size=self.size,
            top=self.top, n_entries_seen=self.n_entries_seen,
            **{name: getattr(self, name)[:self.size] for name in self.FIELDS})

    def load_state_dict(self, state):
        if state.get("format") != BASELINE_REPLAY_FORMAT or state.get("capacity") != self.capacity:
            raise ValueError("Baseline replay format/capacity differs")
        size, top, seen = (state.get(name) for name in ("size", "top", "n_entries_seen"))
        if (any(not isinstance(value, int) for value in (size, top, seen)) or seen < 0
                or size != min(seen, self.capacity) or top != seen % self.capacity):
            raise ValueError("Invalid circular replay counters")
        for name, (tail, dtype) in self.FIELDS.items():
            array = state.get(name)
            if (not isinstance(array, np.ndarray) or array.shape != (size, *tail)
                    or array.dtype != np.dtype(dtype) or not np.isfinite(array).all()):
                raise ValueError(f"Invalid baseline replay {name}")
        done, policy = state["done"], state["next_policies"]
        if (np.any(state["actions"] > 2) or np.any(policy < 0)
                or np.any(state["next_records"][done] != 0) or np.any(policy[done] != 0)
                or not np.allclose(policy[~done].sum(-1), 1., atol=1e-6)):
            raise ValueError("Invalid baseline terminal or next-policy data")
        for name in self.FIELDS:
            setattr(self, name, state[name].copy())
        self.size, self.top, self.n_entries_seen, self._allocated = size, top, seen, size

class LinearHistoryArchive:
    """Every float32 network stored once; snapshots refer to immutable prefixes."""
    def __init__(self, root, network, *, encoder_metadata, config, seed, chunk_iterations=128):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_iterations = int(chunk_iterations)
        if self.chunk_iterations < 1:
            raise ValueError("Positive archive chunk size required")
        state = network.state_dict()
        if any(value.dtype != torch.float32 for value in state.values()):
            raise ValueError("Historical networks must retain float32 precision")
        self.layout = [dict(key=key, shape=list(value.shape), size=value.numel())
                       for key, value in state.items()]
        self.contract = dict(format=ARCHIVE_FORMAT, weighting="linear_one_based",
            layout=self.layout, encoder=encoder_metadata, config=dict(config), seed=int(seed),
            author_commit=AUTHOR_COMMIT, first_model_policy="uniform_legal")
        self.count = 0
        self.chunks, self.pending, self.partial = [], [], []

    def capture(self, network, player, iteration):
        if player != len(self.partial) or iteration != self.count + 1:
            raise ValueError("Archive capture must follow contiguous player-pair updates")
        state = network.state_dict()
        if list(state) != [row["key"] for row in self.layout]:
            raise ValueError("Historical network layout changed")
        arrays = []
        for row in self.layout:
            tensor = state[row["key"]]
            if list(tensor.shape) != row["shape"] or tensor.dtype != torch.float32:
                raise ValueError("Historical network shape/precision changed")
            arrays.append(tensor.detach().cpu().numpy().reshape(-1))
        flat = np.concatenate(arrays)
        if not np.isfinite(flat).all():
            raise FloatingPointError("Refusing to retain a non-finite historical network")
        self.partial.append(flat)
        if len(self.partial) == 2:
            self.pending.append(np.stack(self.partial))
            self.partial = []
            self.count += 1
            if len(self.pending) >= self.chunk_iterations:
                self.flush()

    def flush(self):
        if self.partial:
            raise RuntimeError("Archive persistence requires a complete player pair")
        if not self.pending:
            return
        first = self.count - len(self.pending) + 1
        array = np.stack(self.pending)
        content = hashlib.sha256(array.tobytes()).hexdigest()[:20]
        path = self.root / f"chunk_{first:08d}_{self.count:08d}_{content}.npy"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        else:
            existing = np.load(path, mmap_mode="r", allow_pickle=False)
            if existing.shape != array.shape or existing.dtype != array.dtype or not np.array_equal(existing, array):
                raise ValueError("Immutable archive chunk name/content conflict")
        self.chunks.append(dict(path=path.name, first_iteration=first,
                                last_iteration=self.count, sha256=sha256(path),
                                size_bytes=path.stat().st_size))
        self.pending.clear()

    def manifest(self, checkpoint=None):
        self.flush()
        count = self.count if checkpoint is None else int(checkpoint)
        if not 0 <= count <= self.count:
            raise ValueError("Requested history prefix is not retained")
        return {**self.contract, "completed_iterations": count,
                "chunks": [dict(c) for c in self.chunks if c["first_iteration"] <= count]}

    def checkpoint(self, path=None, *, checkpoint=None):
        manifest = self.manifest(checkpoint)
        if manifest["completed_iterations"] < 1:
            raise ValueError("No trained policy exists before the first iteration")
        path = Path(path) if path is not None else self.root / f"policy_{manifest['completed_iterations']:08d}.json"
        manifest["archive_root"] = os.path.relpath(self.root, path.resolve().parent)
        atomic_json(path, manifest)
        return path

    def state_dict(self):
        return {"root": str(self.root), "chunk_iterations": self.chunk_iterations,
                "manifest": self.manifest()}

    def load_state_dict(self, state, *, root=None):
        manifest = state["manifest"]
        if any(manifest.get(key) != value for key, value in self.contract.items()):
            raise ValueError("Archive scientific contract differs from checkpoint")
        if int(state["chunk_iterations"]) != self.chunk_iterations:
            raise ValueError("Archive chunk size differs from checkpoint")
        candidate_root = Path(state["root"] if root is None else root).resolve()
        _validate_chunks(candidate_root, manifest, verify=True, allow_empty=True)
        # Ignore unreferenced later chunks left by a run interrupted since the
        # last full checkpoint. Content-addressed names prevent future collision.
        self.root, self.count = candidate_root, int(manifest["completed_iterations"])
        self.chunks = [dict(c) for c in manifest["chunks"]]
        self.pending, self.partial = [], []


def _validate_chunks(root, manifest, *, verify, allow_empty=False):
    count = manifest.get("completed_iterations")
    if (not isinstance(count, int) or count < (0 if allow_empty else 1)
            or manifest.get("format") != ARCHIVE_FORMAT
            or manifest.get("weighting") != "linear_one_based"
            or manifest.get("first_model_policy") != "uniform_legal"
            or manifest.get("author_commit") != AUTHOR_COMMIT):
        raise ValueError("Invalid linear historical-policy manifest")
    width = sum(row["size"] for row in manifest["layout"])
    expected = 1
    for chunk in manifest["chunks"]:
        path = root / chunk["path"]
        if path.resolve().parent != root.resolve() or chunk["first_iteration"] != expected:
            raise ValueError("Archive chunks are not an adjacent contiguous prefix")
        last = chunk["last_iteration"]
        if last < expected or expected > count:
            raise ValueError("Archive chunk is outside its declared prefix")
        if path.stat().st_size != chunk["size_bytes"] or (verify and sha256(path) != chunk["sha256"]):
            raise ValueError("Archive chunk integrity mismatch")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (last - expected + 1, 2, width):
            raise ValueError("Archive chunk shape/precision mismatch")
        expected = last + 1
    if expected <= count or (count == 0 and manifest["chunks"]):
        raise ValueError("Incomplete archive prefix")


class LinearArchiveReader:
    def __init__(self, manifest_path, *, verify=True, max_open_chunks=4):
        self.path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.path.read_text())
        self.root = (self.path.parent / self.manifest["archive_root"]).resolve()
        _validate_chunks(self.root, self.manifest, verify=verify)
        self.count = int(self.manifest["completed_iterations"])
        self.layout = self.manifest["layout"]
        self._maps = OrderedDict()
        self.max_open_chunks = int(max_open_chunks)
        if self.max_open_chunks < 1:
            raise ValueError("Positive archive cache size required")

    def weights(self, player, iteration):
        if player not in (0, 1) or not 1 <= iteration <= self.count:
            raise ValueError("Historical network selection outside retained prefix")
        for index, chunk in enumerate(self.manifest["chunks"]):
            if chunk["first_iteration"] <= iteration <= chunk["last_iteration"]:
                if index not in self._maps:
                    self._maps[index] = np.load(self.root / chunk["path"], mmap_mode="r", allow_pickle=False)
                self._maps.move_to_end(index)
                while len(self._maps) > self.max_open_chunks:
                    self._maps.popitem(last=False)
                flat = self._maps[index][iteration - chunk["first_iteration"], player]
                result, offset = {}, 0
                for row in self.layout:
                    stop = offset + row["size"]
                    result[row["key"]] = torch.from_numpy(flat[offset:stop].copy()).reshape(row["shape"])
                    offset = stop
                return result
        raise ValueError("Historical network missing from archive")


def sample_linear_iteration(rng, count):
    """Draw index t with probability t / (T(T+1)/2), without an O(T) array."""
    if count < 1:
        raise ValueError("A historical draw requires at least one network")
    ticket = int(rng.integers(count * (count + 1) // 2))
    # Integer arithmetic avoids rounding a very large triangular boundary.
    return (math.isqrt(1 + 8 * ticket) - 1) // 2 + 1


class DreamFHPSampledPolicy:
    """Native FHP SINGLE: linear draw once per hand; first member is uniform."""
    def __init__(self, manifest_path, *, seed=None, game=None, verify=True):
        from .steinberger_dream_fhp_game import load_fhp_game, serialisable_game_definition
        from .steinberger_dream_fhp_core import DreamFHPAdvantageNet
        from .steinberger_dream_fhp_features import DreamFHPEncoder
        self.game = game or load_fhp_game()
        expected = serialisable_game_definition()["parameters"]
        if any(str(self.game.get_parameters().get(k)) != str(v) for k, v in expected.items()):
            raise ValueError("Policy requires the frozen thesis FHP game")
        self.reader = LinearArchiveReader(manifest_path, verify=verify)
        self.encoder = DreamFHPEncoder()
        if self.reader.manifest["encoder"] != self.encoder.metadata():
            raise ValueError("Historical policy feature contract differs")
        config = self.reader.manifest["config"]
        with torch.random.fork_rng(devices=[]):
            self.networks = [DreamFHPAdvantageNet(dim=config["network_width"]).eval() for _ in range(2)]
        self.rng = np.random.default_rng(seed)
        self.selected_iterations = {}
        self._loaded_iterations = {}

    def begin_episode(self, *, seed=None):
        rng = self.rng if seed is None else np.random.default_rng(seed)
        self.selected_iterations = {}
        # Preserve both independent historical draws even when this policy is
        # assigned only one seat. Loading is deferred until that seat acts.
        for player in range(2):
            self.selected_iterations[player] = sample_linear_iteration(rng, self.reader.count)

    def action_probabilities(self, state, player_id=None):
        from .steinberger_dream_fhp_core import regret_matching
        if not self.selected_iterations:
            raise RuntimeError("Call begin_episode once before each hand")
        player = state.current_player() if player_id is None else int(player_id)
        if state.is_terminal() or state.is_chance_node():
            return {}
        if player != state.current_player():
            raise ValueError("Only the acting player's observable policy can be queried")
        iteration = self.selected_iterations[player]
        if iteration == 1:
            actions = state.legal_actions()
            return {int(action): 1. / len(actions) for action in actions}
        if self._loaded_iterations.get(player) != iteration:
            self.networks[player].load_state_dict(self.reader.weights(player, iteration), strict=True)
            self._loaded_iterations[player] = iteration
        record = self.encoder.encode(state)
        features, masks = self.encoder.encode_batch(np.asarray([record], dtype=np.uint64))
        with torch.no_grad():
            values = self.networks[player](features, masks)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite historical-policy predictions")
            probabilities = regret_matching(values, masks)[0].cpu().numpy()
        return {int(a): float(probabilities[a]) for a in state.legal_actions()}


def load_archive_policy(manifest_path, *, seed=None, game=None, verify=True):
    return DreamFHPSampledPolicy(manifest_path, seed=seed, game=game, verify=verify)
