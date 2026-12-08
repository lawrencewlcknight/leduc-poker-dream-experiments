"""Author DREAM FHP learner on the thesis's three-card fixed-limit game.

Learning rules follow Eric Steinberger's MIT-licensed DREAM d2c5e31 and its
vendored PokerRL. Twelve logical actors retain independent replay and random
streams while executing sequentially with central fitting. This is a game and
execution transfer, not a bitwise reproduction of the released distributed run.
See THIRD_PARTY_NOTICES_DREAM_FHP.md for source attribution.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .steinberger_dream_fhp_game import load_fhp_game, serialisable_game_definition
from .steinberger_dream_fhp_core import DreamFHPAdvantageNet, DreamFHPBaselineNet, regret_matching
from .steinberger_dream_fhp_features import DreamFHPEncoder, REWARD_SCALE
from .steinberger_dream_fhp_storage import (
    AUTHOR_COMMIT, CompactAdvantageReplay, CompactBaselineReplay,
    LinearHistoryArchive, atomic_torch_save, load_archive_policy,
)

DEFAULT_CONFIG = dict(network_width=64, logical_shards=12, num_traversals=4166,
    advantage_train_steps=4000, batch_size=833, memory_capacity=3_333_333,
    baseline_train_steps=2000, baseline_batch_size=170, baseline_memory_capacity=200_000,
    epsilon=.5, learning_rate=.001, grad_clip_norm=1., torch_num_threads=8,
    archive_chunk_iterations=128, inference_cache_size=20_000)
CHECKPOINT_FORMAT = "steinberger_dream_fhp_solver_v1"


def _gradients(network, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite DREAM fitting loss")
    network.zero_grad(set_to_none=True)
    loss.backward()
    gradients = {}
    for name, parameter in network.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Missing/nonfinite DREAM gradient: {name}")
        gradients[name] = parameter.grad.detach().clone()
    return gradients


def _average_gradients(network, sources, losses):
    network.zero_grad(set_to_none=True)
    if not sources:
        return None, None, 0
    gradients = {name: torch.stack([source[name] for source in sources]).mean(0)
                 for name, _ in network.named_parameters()}
    return gradients, float(np.mean(losses)), len(sources)


def mean_shard_gradients(network, buffers, encoder, generators, *, batch_size, device="cpu"):
    """Unclipped mean of eligible actor gradients, with each actor's normalizer.

    Underfilled shards contribute no gradient; all other shards contribute
    equally, regardless of replay size. The central caller clips once.
    """
    sources, losses = [], []
    for replay, generator in zip(buffers, generators):
        if len(replay) < batch_size:
            continue
        batch = replay.sample(batch_size, generator, device=device)
        features, masks = encoder.encode_batch(batch.records, device=device)
        loss = ((network(features, masks) - batch.targets).square()
                * batch.loss_weights[:, None]).mean()
        sources.append(_gradients(network, loss))
        losses.append(float(loss.detach()))
    return _average_gradients(network, sources, losses)


class DreamFHPSolver:
    """Outcome sampling, per-actor replay and one persistent privileged critic.

    Initialization, actor NumPy streams and actor Torch streams are private to
    this learner. Saving and evaluation cannot perturb training draws. Full
    checkpoints are supported only after complete two-player outer iterations.
    """
    def __init__(self, config=None, seed=1234, device="cpu", archive_dir=None):
        unknown = set(config or {}) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown DREAM FHP configuration: {sorted(unknown)}")
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        for key, value in self.config.items():
            if key in ("learning_rate", "grad_clip_norm", "epsilon"):
                if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be positive and finite")
            else:
                if isinstance(value, bool) or int(value) != value or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
                self.config[key] = int(value)
        if self.config["network_width"] != 64 or self.config["epsilon"] > 1:
            raise ValueError("DREAM FHP requires width64 and exploration in (0,1]")
        if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**32:
            raise ValueError("Seed must be a uint32 integer")
        self.seed, self.device = int(seed), torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("The validated DREAM FHP transfer supports CPU execution")
        torch.set_num_threads(self.config["torch_num_threads"])
        self.game, self.encoder = load_fhp_game(), DreamFHPEncoder()
        self._model_rng = torch.Generator().manual_seed(self.seed).get_state()
        self.networks = [self._new_network() for _ in range(2)]
        self.advantage_networks = self.networks
        self.baseline_network = self._new_network(baseline=True)
        self.baseline_optimizer = self._optimizer(self.baseline_network)
        self.sampling_baselines = [self._new_network(baseline=True)
                                   for _ in range(self.config["logical_shards"])]
        sequences = np.random.SeedSequence([self.seed, 203917]).spawn(self.config["logical_shards"])
        self.actor_numpy_rngs, self.actor_torch_rngs = [], []
        for sequence in sequences:
            numpy_seed, torch_seed = sequence.generate_state(2, dtype=np.uint32)
            self.actor_numpy_rngs.append(np.random.RandomState(int(numpy_seed)))
            self.actor_torch_rngs.append(torch.Generator().manual_seed(int(torch_seed)))
        self.advantage_buffers = [[CompactAdvantageReplay(self.config["memory_capacity"], rng)
                                  for rng in self.actor_numpy_rngs] for _ in range(2)]
        self.baseline_buffers = [CompactBaselineReplay(self.config["baseline_memory_capacity"])
                                 for _ in sequences]
        self._archive_dir_explicit = archive_dir is not None
        self._temporary_archive = None
        if archive_dir is None:
            self._temporary_archive = tempfile.TemporaryDirectory(prefix="dream_fhp_")
            archive_dir = self._temporary_archive.name
        self.archive = LinearHistoryArchive(archive_dir, self.networks[0],
            encoder_metadata=self.encoder.metadata(), config=self.config, seed=self.seed,
            chunk_iterations=self.config["archive_chunk_iterations"])
        self.completed_iterations = self.nodes_touched = self.traversals_completed = 0
        self.decision_nodes_touched = self.chance_nodes_touched = self.terminal_nodes_touched = 0
        self.advantage_gradient_steps = self.baseline_gradient_steps = 0
        self._inside_iteration = False
        self._clear_caches()

    def _clear_caches(self):
        self._caches = [OrderedDict(), OrderedDict()]
        self._baseline_caches = [OrderedDict() for _ in range(self.config["logical_shards"])]

    def _new_network(self, *, baseline=False):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self._model_rng)
            cls = DreamFHPBaselineNet if baseline else DreamFHPAdvantageNet
            network = cls(dim=self.config["network_width"])
            self._model_rng = torch.get_rng_state().clone()
        return network.to(self.device)

    def _optimizer(self, network):
        # Torch1.5 bias-correction/epsilon convention; scalar modern CPU kernel.
        return torch.optim.Adam(network.parameters(), lr=self.config["learning_rate"],
            betas=(.9, .999), eps=1e-8, weight_decay=0., amsgrad=False,
            foreach=False, fused=False)

    def _cache(self, cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > self.config["inference_cache_size"]:
            cache.popitem(last=False)
        return value

    def _strategy(self, record, player):
        key, cache = int(record), self._caches[player]
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        features, masks = self.encoder.encode_batch(np.asarray([record], dtype=np.uint64), device=self.device)
        if self.completed_iterations == 0:
            probabilities = (masks / masks.sum(-1, keepdim=True))[0].cpu().numpy().copy()
        else:
            self.networks[player].eval()
            with torch.no_grad():
                values = self.networks[player](features, masks)
                if not torch.isfinite(values).all():
                    raise FloatingPointError("Nonfinite current regret predictions")
                probabilities = regret_matching(values, masks)[0].cpu().numpy().copy()
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Nonfinite current policy")
        return self._cache(cache, key, probabilities)

    def _sample_action(self, probabilities, actor):
        return int(torch.multinomial(torch.as_tensor(probabilities, dtype=torch.float32), 1,
                                     generator=self.actor_torch_rngs[actor]).item())

    def _sample_chance(self, state, actor):
        actions, probabilities = zip(*state.chance_outcomes())
        return int(self.actor_numpy_rngs[actor].choice(actions, p=probabilities))

    def _advance_chance(self, state, actor):
        while state.is_chance_node():
            self.nodes_touched += 1
            self.chance_nodes_touched += 1
            state = state.child(self._sample_chance(state, actor))
        return state

    @torch.no_grad()
    def _baseline_values(self, state, actor):
        record = self.encoder.encode_baseline(state)
        cache = self._baseline_caches[actor]
        key = int(record)
        if key in cache:
            cache.move_to_end(key)
            return cache[key].copy()
        network = self.sampling_baselines[actor] if self.completed_iterations == 0 else self.baseline_network
        network.eval()
        features, masks = self.encoder.encode_baseline_batch(np.asarray([record], dtype=np.uint64), device=self.device)
        values = network(features, masks)[0].cpu().numpy().copy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite critic predictions")
        return self._cache(cache, key, values).copy()

    def _traverse(self, state, traverser, iteration, actor, sample_reach=1.0):
        state = self._advance_chance(state, actor)
        self.nodes_touched += 1
        if state.is_terminal():
            self.terminal_nodes_touched += 1
            return np.float32(state.returns()[traverser] / REWARD_SCALE), np.zeros(3, np.float32)
        self.decision_nodes_touched += 1
        player = int(state.current_player())
        record = self.encoder.encode(state)
        strategy = np.asarray(self._strategy(record, player), dtype=np.float32)
        mask = np.asarray(state.legal_actions_mask(), dtype=np.float32)
        n_actions = int(mask.sum())
        if player == traverser:
            sampling = (1 - self.config["epsilon"]) * strategy + self.config["epsilon"] * mask / n_actions
        else:
            sampling = strategy
        action = self._sample_action(sampling, actor)
        if action not in state.legal_actions() or sampling[action] <= 0:
            raise ValueError("Outcome sampling selected an illegal/zero-probability action")
        child = self._advance_chance(state.child(action), actor)
        done = child.is_terminal()
        weight = np.float32(iteration) / np.float32(sample_reach)
        next_reach = np.float32(sample_reach)
        if player == traverser:
            next_reach = np.float32(next_reach * sampling[action] * n_actions)
        value, next_strategy = self._traverse(child, traverser, iteration, actor, next_reach)
        utility = np.asarray(self._baseline_values(state, actor), dtype=np.float32) * (1 if traverser == 0 else -1)
        utility *= mask
        utility[action] += (value - utility[action]) / sampling[action]
        expected = np.sum(utility * strategy, dtype=np.float32)
        if player == traverser:
            self.advantage_buffers[player][actor].add(record, (utility - expected) * mask, weight)
        self.baseline_buffers[actor].add(self.encoder.encode_baseline(state), action,
            np.float32(child.returns()[0] / REWARD_SCALE) if done else 0.,
            np.uint64(0) if done else self.encoder.encode_baseline(child), next_strategy, done)
        return expected, strategy

    def _apply(self, network, optimizer, gradients):
        for name, parameter in network.named_parameters():
            parameter.grad = gradients[name]
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), self.config["grad_clip_norm"],
                                              error_if_nonfinite=True, foreach=False)
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in network.parameters()):
            raise FloatingPointError("Nonfinite fitted DREAM weights")
        return float(norm)

    def _fit_player(self, player):
        started = time.perf_counter()
        self.networks[player] = self._new_network()
        network = self.networks[player]
        network.train()
        optimizer = self._optimizer(network)
        losses, contributors, norms = [], [], []
        if any(len(replay) >= self.config["batch_size"] for replay in self.advantage_buffers[player]):
            for _ in range(self.config["advantage_train_steps"]):
                gradients, loss, count = mean_shard_gradients(network, self.advantage_buffers[player],
                    self.encoder, self.actor_torch_rngs, batch_size=self.config["batch_size"], device=self.device)
                if gradients is not None:
                    norms.append(self._apply(network, optimizer, gradients))
                    losses.append(loss)
                    contributors.append(count)
        network.eval()
        self._caches[player].clear()
        return dict(player=player, steps=len(losses), mean_loss=float(np.mean(losses)) if losses else None,
            last_loss=losses[-1] if losses else None, fit_seconds=time.perf_counter() - started,
            contributing_shards=min(contributors) if contributors else 0,
            mean_gradient_norm=float(np.mean(norms)) if norms else None, reinitialized=True)

    @torch.no_grad()
    def _baseline_targets(self, batch):
        targets = batch.rewards.clone()
        alive = ~batch.done
        if alive.any():
            records = batch.next_records[alive.cpu().numpy()]
            features, masks = self.encoder.encode_baseline_batch(records, device=self.device)
            q = self.baseline_network(features, masks)
            targets[alive] += (q * batch.next_policies[alive]).sum(-1)
        return targets

    def _baseline_gradients(self):
        sources, losses = [], []
        for replay, generator in zip(self.baseline_buffers, self.actor_torch_rngs):
            if len(replay) < self.config["baseline_batch_size"]:
                continue
            batch = replay.sample(self.config["baseline_batch_size"], generator, device=self.device)
            features, masks = self.encoder.encode_baseline_batch(batch.records, device=self.device)
            prediction = self.baseline_network(features, masks).gather(1, batch.actions[:, None]).squeeze(1)
            target = self._baseline_targets(batch)
            loss = (prediction - target).square().mean()
            sources.append(_gradients(self.baseline_network, loss))
            losses.append(float(loss.detach()))
        return _average_gradients(self.baseline_network, sources, losses)

    def _fit_baseline(self):
        started = time.perf_counter()
        losses, contributors, norms = [], [], []
        self.baseline_network.train()
        if any(len(replay) >= self.config["baseline_batch_size"] for replay in self.baseline_buffers):
            for _ in range(self.config["baseline_train_steps"]):
                gradients, loss, count = self._baseline_gradients()
                if gradients is not None:
                    norms.append(self._apply(self.baseline_network, self.baseline_optimizer, gradients))
                    losses.append(loss)
                    contributors.append(count)
        self.baseline_network.eval()
        self._baseline_caches = [OrderedDict() for _ in range(self.config["logical_shards"])]
        return dict(steps=len(losses), mean_loss=float(np.mean(losses)) if losses else None,
            last_loss=losses[-1] if losses else None, fit_seconds=time.perf_counter() - started,
            contributing_shards=min(contributors) if contributors else 0,
            mean_gradient_norm=float(np.mean(norms)) if norms else None, reinitialized=False)

    def train_iteration(self):
        if self._inside_iteration:
            raise RuntimeError("An incomplete outer iteration must be restored from checkpoint")
        self._inside_iteration = True
        started = time.perf_counter()
        iteration = self.completed_iterations + 1
        traversal_seconds = archive_seconds = 0.
        fits = []
        for player in range(2):
            clock = time.perf_counter()
            for actor in range(self.config["logical_shards"]):
                for _ in range(self.config["num_traversals"]):
                    self._traverse(self.game.new_initial_state(), player, iteration, actor)
                    self.traversals_completed += 1
            traversal_seconds += time.perf_counter() - clock
            fit = self._fit_player(player)
            fits.append(fit)
            self.advantage_gradient_steps += fit["steps"]
            clock = time.perf_counter()
            self.archive.capture(self.networks[player], player, iteration)
            archive_seconds += time.perf_counter() - clock
        baseline = self._fit_baseline()
        self.baseline_gradient_steps += baseline["steps"]
        self.completed_iterations = iteration
        self._inside_iteration = False
        self._clear_caches()
        return dict(iteration=iteration, alternating_player_updates=2 * iteration,
            nodes_touched=self.nodes_touched, decision_nodes_touched=self.decision_nodes_touched,
            chance_nodes_touched=self.chance_nodes_touched, terminal_nodes_touched=self.terminal_nodes_touched,
            traversals_completed=self.traversals_completed, traversal_seconds=traversal_seconds,
            advantage_fit_seconds=sum(fit["fit_seconds"] for fit in fits),
            baseline_fit_seconds=baseline["fit_seconds"], archive_seconds=archive_seconds,
            active_seconds=time.perf_counter() - started, advantage_fits=fits, baseline_fit=baseline,
            advantage_gradient_steps=self.advantage_gradient_steps, baseline_gradient_steps=self.baseline_gradient_steps,
            advantage_buffer_sizes=[sum(map(len, buffers)) for buffers in self.advantage_buffers],
            replay_shard_sizes=[[len(replay) for replay in buffers] for buffers in self.advantage_buffers],
            baseline_buffer_size=sum(map(len, self.baseline_buffers)),
            baseline_shard_sizes=list(map(len, self.baseline_buffers)), archive_sizes=[self.archive.count] * 2)

    def _require_boundary(self):
        if self._inside_iteration or self.archive.partial or self.archive.count != self.completed_iterations:
            raise RuntimeError("Persistence/evaluation requires a complete two-player iteration")

    def state_dict(self):
        """Immediate-save payload: compact replay arrays are borrowed, not cloned.

        The referenced archive directory is required for restoration. Fresh-fit
        advantage optimizers have no continuing state; the critic optimizer does.
        """
        self._require_boundary()
        return dict(format=CHECKPOINT_FORMAT, config=copy.deepcopy(self.config), seed=self.seed,
            game=serialisable_game_definition(), encoder=self.encoder.metadata(), author_commit=AUTHOR_COMMIT,
            completed_iterations=self.completed_iterations, nodes_touched=self.nodes_touched,
            decision_nodes_touched=self.decision_nodes_touched, chance_nodes_touched=self.chance_nodes_touched,
            terminal_nodes_touched=self.terminal_nodes_touched, traversals_completed=self.traversals_completed,
            advantage_gradient_steps=self.advantage_gradient_steps, baseline_gradient_steps=self.baseline_gradient_steps,
            networks=[network.state_dict() for network in self.networks],
            baseline_network=self.baseline_network.state_dict(), baseline_optimizer=self.baseline_optimizer.state_dict(),
            sampling_baselines=[network.state_dict() for network in self.sampling_baselines],
            buffers=[[replay.state_dict() for replay in buffers] for buffers in self.advantage_buffers],
            baseline_buffers=[replay.state_dict() for replay in self.baseline_buffers],
            model_rng=self._model_rng.clone(), actor_numpy_rngs=[rng.get_state() for rng in self.actor_numpy_rngs],
            actor_torch_rngs=[rng.get_state() for rng in self.actor_torch_rngs], archive=self.archive.state_dict())

    def load_state_dict(self, state):
        if state.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("Unsupported DREAM FHP checkpoint")
        expected = dict(config=self.config, seed=self.seed, game=serialisable_game_definition(),
                        encoder=self.encoder.metadata(), author_commit=AUTHOR_COMMIT)
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("Saved DREAM configuration, game, seed or source differs")
        counters = ("completed_iterations", "nodes_touched", "decision_nodes_touched", "chance_nodes_touched",
                    "terminal_nodes_touched", "traversals_completed", "advantage_gradient_steps", "baseline_gradient_steps")
        if any(type(state.get(name)) is not int or state[name] < 0 for name in counters):
            raise ValueError("Invalid DREAM checkpoint counters")
        if state["nodes_touched"] != sum(state[name] for name in counters[2:5]):
            raise ValueError("Saved training node counters disagree")
        completed, shards = state["completed_iterations"], self.config["logical_shards"]
        if state["traversals_completed"] != completed * 2 * shards * self.config["num_traversals"]:
            raise ValueError("Saved traversal count disagrees with completed iterations")
        if (state["advantage_gradient_steps"] > completed * 2 * self.config["advantage_train_steps"]
                or state["baseline_gradient_steps"] > completed * self.config["baseline_train_steps"]):
            raise ValueError("Saved gradient count exceeds completed fits")
        if (len(state["networks"]) != 2 or len(state["buffers"]) != 2
                or any(len(buffers) != shards for buffers in state["buffers"])
                or any(len(state[name]) != shards for name in
                       ("sampling_baselines", "baseline_buffers", "actor_numpy_rngs", "actor_torch_rngs"))):
            raise ValueError("Saved logical-actor population differs")
        if state["archive"]["manifest"]["completed_iterations"] != completed:
            raise ValueError("Learner and archive prefix disagree")
        for buffers in state["buffers"]:
            for replay in buffers:
                for start in range(0, replay["size"], 100_000):
                    self.encoder.validate_records(replay["records"][start:start + 100_000])
        for replay in state["baseline_buffers"]:
            for start in range(0, replay["size"], 100_000):
                stop = start + 100_000
                self.encoder.validate_baseline_records(replay["records"][start:stop])
                alive = ~replay["done"][start:stop]
                self.encoder.validate_baseline_records(replay["next_records"][start:stop][alive])
        self.archive.load_state_dict(state["archive"], root=self.archive.root if self._archive_dir_explicit else None)
        pairs = [*zip(self.networks, state["networks"]),
                 (self.baseline_network, state["baseline_network"]),
                 *zip(self.sampling_baselines, state["sampling_baselines"])]
        for network, weights in pairs:
            network.load_state_dict(weights, strict=True)
            if any(not torch.isfinite(parameter).all() for parameter in network.parameters()):
                raise ValueError("Saved network contains nonfinite values")
        self.baseline_optimizer.load_state_dict(state["baseline_optimizer"])
        for values in self.baseline_optimizer.state.values():
            if any(isinstance(value, torch.Tensor) and not torch.isfinite(value).all() for value in values.values()):
                raise ValueError("Saved critic optimizer contains nonfinite state")
        for player, buffers in enumerate(self.advantage_buffers):
            for actor, replay in enumerate(buffers):
                replay.load_state_dict(state["buffers"][player][actor])
        for actor, replay in enumerate(self.baseline_buffers):
            replay.load_state_dict(state["baseline_buffers"][actor])
            self.actor_numpy_rngs[actor].set_state(state["actor_numpy_rngs"][actor])
            self.actor_torch_rngs[actor].set_state(state["actor_torch_rngs"][actor].cpu())
        self._model_rng = state["model_rng"].cpu().clone()
        for name in counters:
            setattr(self, name, state[name])
        self._inside_iteration = False
        self._clear_caches()

    def save_checkpoint(self, path):
        atomic_torch_save(path, self.state_dict())
        return Path(path)

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state_dict(state["solver"] if "solver" in state else state)

    def export_policy(self, path, *, checkpoint=None):
        self._require_boundary()
        return self.archive.checkpoint(path=path, checkpoint=checkpoint)

    def policy(self, checkpoint=None):
        self._require_boundary()
        path = Path(checkpoint) if isinstance(checkpoint, (str, Path)) else self.archive.checkpoint(checkpoint=checkpoint)
        return load_archive_policy(path, game=self.game, verify=True)

    def fidelity_metadata(self):
        shards = self.config["logical_shards"]
        parameters = sum(parameter.numel() for parameter in self.networks[0].parameters())
        return dict(author_commit=AUTHOR_COMMIT, vendored_pokerrl=True,
            source_configuration="FHP_DREAM.py + HYPERS.py + TrainingProfile.py",
            game=serialisable_game_definition(), encoder=self.encoder.metadata(),
            adaptation="Released DREAM Flop3Holdem learner transferred to thesis fixed-limit FHP",
            logical_shards=shards, physical_execution="Sequential logical actors; central CPU fitting",
            traversals_per_player_iteration=shards * self.config["num_traversals"],
            effective_batch_size=shards * self.config["batch_size"],
            effective_baseline_batch_size=shards * self.config["baseline_batch_size"],
            replay_capacity_per_player=shards * self.config["memory_capacity"],
            baseline_replay_capacity=shards * self.config["baseline_memory_capacity"],
            maximum_replay_bytes=(2 * shards * self.config["memory_capacity"] * CompactAdvantageReplay.bytes_per_record
                                  + shards * self.config["baseline_memory_capacity"] * CompactBaselineReplay.bytes_per_record),
            network_parameters=parameters,
            baseline_parameters=sum(parameter.numel() for parameter in self.baseline_network.parameters()),
            archive_bytes_per_outer_iteration=2 * parameters * 4, reward_scale=REWARD_SCALE,
            advantage_initialization="Fresh random network and scalar Torch1.5-equivalent Adam per player fit",
            critic="Shared P0-value critic; both private hands; persistent scalar Adam; stored next-strategy targets",
            initialization="Uniform policies for entire first outer iteration; independently initialized sampling critic per actor",
            replay="Separate actor reservoirs; preincrement acceptance; nonmonotone float importance label / last accepted label",
            gradient_aggregation="Mean of contributing actor gradients, then one global norm clip and central optimizer step",
            history="All post-fit float32 networks; linear weights1..T; one draw per player per hand; first member plays uniformly",
            rng="Independent NumPy/Torch actor streams and saved central initialization stream; simulator streams differ from native",
            checkpoint="Complete outer boundary; critic optimizer, all replay/RNG streams and shared archive prefix retained",
            strategy_output="SINGLE only, as released FHP script; no average-policy replay or network",
            terminal_adapter="Terminal next-Q omitted; native TD multiplies it by zero",
            policy_cost="Sampled play loads selected historical weights; no exhaustive FHP state enumeration")


__all__ = ["DreamFHPSolver", "DEFAULT_CONFIG", "mean_shard_gradients", "load_archive_policy"]
