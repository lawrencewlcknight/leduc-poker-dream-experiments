"""Author-reference DREAM learner on OpenSpiel Standard Leduc.

Ported from Eric Steinberger's MIT-licensed DREAM d2c5e31 (2020), with
game/evaluation/checkpoint infrastructure reused from this project's SD-CFR
reference port. See THIRD_PARTY_NOTICES_DREAM.md and experiment README.
"""
from __future__ import annotations

import copy
import hashlib
import random
import time

import numpy as np
import pyspiel
import torch
from open_spiel.python import policy as osp_policy

from .steinberger_dream_core import (DreamAdvantageNet, DreamAverageNet,
                                     DreamBaselineNet, regret_matching)
from .steinberger_dream_leduc import build_leduc_info_table
from .steinberger_dream_replay import DreamReservoir, DreamBaselineReplay

AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
REWARD_SCALE = 13.0 / 5.0
DEFAULT_CONFIG = dict(network_width=64, num_traversals=900,
    advantage_train_steps=3000, batch_size=2048, memory_capacity=2_000_000,
    baseline_train_steps=1000, baseline_batch_size=512, baseline_memory_capacity=200_000,
    average_train_steps=4000, average_batch_size=2048, average_memory_capacity=2_000_000,
    epsilon=0.5, learning_rate=0.001, grad_clip_norm=1.0, torch_num_threads=1)


def capture_rng():
    result = dict(python=random.getstate(), numpy=np.random.get_state(),
                  torch=torch.get_rng_state().clone())
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state_all()
    return result


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def clone_weights(network):
    return {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}


class DreamTabularPolicy(osp_policy.Policy):
    def __init__(self, game, rows):
        super().__init__(game, [0, 1])
        self.rows = rows
        self.table = rows

    def action_probabilities(self, state, player_id=None):
        if state.is_terminal():
            return {}
        if state.is_chance_node():
            return dict(state.chance_outcomes())
        actor = state.current_player()
        if player_id is not None and player_id != actor:
            raise ValueError("Only the acting player may query the policy")
        row = self.rows[(actor, state.information_state_string(actor))]
        return {a: float(row[a]) for a in state.legal_actions()}


class SteinbergerDREAMSolver:
    """Independent outcome-sampling learner; complete-iteration checkpoints only.

    The critic learns player-zero values with privileged training inputs. Actor
    and average-policy networks receive only their own private hand and public
    information. Average-policy fitting is diagnostic and RNG-isolated.
    """
    def __init__(self, config=None, seed=1234, device="cpu"):
        unknown = set(config or {}) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        if self.config["network_width"] != 64:
            raise ValueError("Author Leduc network dimension is 64")
        for key, value in self.config.items():
            if key in ("epsilon", "learning_rate", "grad_clip_norm"):
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid {key}")
            elif int(value) != value or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.config["epsilon"] > 1 or int(seed) != seed or not 0 <= seed < 2**32:
            raise ValueError("Invalid epsilon or seed")
        self.seed, self.device = int(seed), torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Reference runner supports CPU and CUDA only")
        torch.set_num_threads(int(self.config["torch_num_threads"]))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.game = pyspiel.load_game("leduc_poker")
        self.table = build_leduc_info_table(self.game)
        self._keys = sorted(self.table.key_to_index, key=self.table.key_to_index.get)
        self._features = torch.as_tensor(self.table.features, device=self.device)
        self._masks = torch.as_tensor(self.table.legal_masks, device=self.device)
        self._baseline_features = torch.as_tensor(self.table.baseline_features, device=self.device)
        self._baseline_masks = torch.as_tensor(self.table.baseline_legal_masks, device=self.device)
        fingerprint = hashlib.sha256()
        for array in (self.table.features, self.table.legal_masks,
                      self.table.baseline_features, self.table.baseline_legal_masks):
            fingerprint.update(np.asarray(array).tobytes())
        self._table_fingerprint = fingerprint.hexdigest()
        self.networks = [DreamAdvantageNet().to(self.device) for _ in range(2)]
        self.advantage_networks = self.networks
        self.baseline_network = DreamBaselineNet().to(self.device)
        # Released LA and parameter server initialize independently; initial
        # baseline synchronization occurs only at the first critic fit.
        self.sampling_baseline = DreamBaselineNet().to(self.device)
        self.baseline_optimizer = self._optimizer(self.baseline_network)
        self.advantage_buffers = [DreamReservoir(self.config["memory_capacity"]) for _ in range(2)]
        self.average_buffers = [DreamReservoir(self.config["average_memory_capacity"]) for _ in range(2)]
        self.baseline_buffer = DreamBaselineReplay(self.config["baseline_memory_capacity"])
        self.history = [[], []]
        self.completed_iterations = self.nodes_touched = self.traversals_completed = 0
        self.decision_nodes_touched = self.chance_nodes_touched = self.terminal_nodes_touched = 0
        self.advantage_gradient_steps = self.baseline_gradient_steps = 0
        self._cfr_iter = 0
        self._inside_iteration = False
        self._strategy_tables = [None, None]
        self._baseline_table = None
        self.last_average_fit_stats = None

    def _optimizer(self, network):
        # Torch 1.5 uses bias-corrected second-moment epsilon placement, as
        # modern scalar Adam. Do not reuse the SD-CFR Torch 0.4.1 optimiser.
        return torch.optim.Adam(network.parameters(), lr=self.config["learning_rate"],
                                betas=(0.9, 0.999), eps=1e-8, foreach=False)

    @torch.no_grad()
    def _network_probabilities(self, network):
        network.eval()
        values = network(self._features, self._masks)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite regret predictions")
        result = regret_matching(values, self._masks)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite strategy")
        return result.cpu().numpy().copy()

    def _strategy(self, info_id, player):
        if self._cfr_iter == 0:
            mask = self.table.legal_masks[info_id]
            return mask / mask.sum()
        if self._strategy_tables[player] is None:
            self._strategy_tables[player] = self._network_probabilities(self.networks[player])
        return self._strategy_tables[player][info_id]

    def _sample_action(self, probabilities):
        return int(torch.multinomial(torch.as_tensor(probabilities, dtype=torch.float32), 1).item())

    def _sample_chance(self, state):
        actions, probabilities = zip(*state.chance_outcomes())
        return int(np.random.choice(actions, p=probabilities))

    @torch.no_grad()
    def _baseline_values(self, state):
        if self._baseline_table is None:
            network = self.sampling_baseline if self.completed_iterations == 0 else self.baseline_network
            network.eval()
            self._baseline_table = network(self._baseline_features, self._baseline_masks).cpu().numpy()
            if not np.isfinite(self._baseline_table).all():
                raise FloatingPointError("Nonfinite baseline predictions")
        return self._baseline_table[self.table.baseline_index(state)].copy()

    def _advance_chance(self, state):
        while state.is_chance_node():
            self.nodes_touched += 1
            self.chance_nodes_touched += 1
            state = state.child(self._sample_chance(state))
        return state

    def _traverse(self, state, traverser, iteration, sample_reach=1.0):
        state = self._advance_chance(state)
        self.nodes_touched += 1
        if state.is_terminal():
            self.terminal_nodes_touched += 1
            return np.float32(state.returns()[traverser] / REWARD_SCALE), np.zeros(3, np.float32)
        self.decision_nodes_touched += 1
        actor = int(state.current_player())
        info_id = self.table.index(state)
        mask = self.table.legal_masks[info_id]
        strategy = np.asarray(self._strategy(info_id, actor), dtype=np.float32)
        n_actions = int(mask.sum())
        if actor == traverser:
            eps = self.config["epsilon"]
            sampling = (1 - eps) * strategy + eps * mask / n_actions
        else:
            sampling = strategy
        action = self._sample_action(sampling)
        if action not in state.legal_actions() or sampling[action] <= 0:
            raise ValueError("Sampled action must have positive legal probability")
        child = self._advance_chance(state.child(action))
        done = child.is_terminal()
        weight = np.float32(iteration) / np.float32(sample_reach)
        # Author average examples are recorded before recursion, only at the
        # opponent's decisions, and cancel the traverser's sampling reach.
        if actor != traverser:
            self.average_buffers[actor].add(info_id, strategy, weight)
        next_reach = np.float32(sample_reach)
        if actor == traverser:
            next_reach = np.float32(next_reach * sampling[action] * n_actions)
        value, next_strategy = self._traverse(child, traverser, iteration, next_reach)
        utility = np.asarray(self._baseline_values(state), dtype=np.float32) * (1 if traverser == 0 else -1)
        utility = utility * mask
        utility[action] += (value - utility[action]) / sampling[action]
        expected = np.sum(utility * strategy, dtype=np.float32)
        if actor == traverser:
            regrets = (utility - expected) * mask
            self.advantage_buffers[traverser].add(info_id, regrets, weight)
        self.baseline_buffer.add(self.table.baseline_index(state), action,
            np.float32(child.returns()[0] / REWARD_SCALE) if done else 0.0,
            -1 if done else self.table.baseline_index(child), next_strategy, done)
        return expected, strategy

    def _fit_reservoir(self, network, buffer, steps, batch_size, *, average=False):
        optimizer = self._optimizer(network)
        losses = []
        # Native NetWrapperBase skips batches until the reservoir is large
        # enough, even though later draws use replacement.
        if len(buffer) < batch_size:
            network.eval()
            return dict(steps=0, mean_loss=None, last_loss=None)
        network.train()
        for _ in range(int(steps)):
            ids, targets, weights = buffer.sample(batch_size, self.device)
            prediction = network(self._features[ids], self._masks[ids])
            if average:
                prediction = torch.softmax(prediction, dim=-1)
            loss = ((prediction - targets).square() * weights[:, None]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DREAM fitting loss")
            torch.nn.utils.clip_grad_norm_(network.parameters(), self.config["grad_clip_norm"],
                                           error_if_nonfinite=True, foreach=False)
            optimizer.step()
            losses.append(float(loss.detach()))
        network.eval()
        return dict(steps=len(losses), mean_loss=float(np.mean(losses)), last_loss=losses[-1])

    def _baseline_targets(self, batch):
        _, _, rewards, next_ids, next_policies, done = batch
        targets = rewards.clone()
        alive = ~done
        # Terminal next observations/masks are unused by the source target.
        # Avoid evaluating their undefined OpenSpiel decision representation.
        with torch.no_grad():
            if alive.any():
                ids = next_ids[alive]
                q = self.baseline_network(self._baseline_features[ids], self._baseline_masks[ids])
                targets[alive] += (q * next_policies[alive]).sum(-1)
        return targets

    def _fit_baseline(self):
        losses = []
        batch_size = self.config["baseline_batch_size"]
        if len(self.baseline_buffer) < batch_size:
            return dict(steps=0, mean_loss=None, last_loss=None)
        self.baseline_network.train()
        for _ in range(self.config["baseline_train_steps"]):
            batch = self.baseline_buffer.sample(batch_size, self.device)
            ids, actions = batch[:2]
            prediction = self.baseline_network(self._baseline_features[ids], self._baseline_masks[ids])
            prediction = prediction.gather(1, actions[:, None]).squeeze(1)
            target = self._baseline_targets(batch)
            loss = (prediction - target).square().mean()
            self.baseline_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite critic loss")
            torch.nn.utils.clip_grad_norm_(self.baseline_network.parameters(), self.config["grad_clip_norm"],
                                           error_if_nonfinite=True, foreach=False)
            self.baseline_optimizer.step()
            losses.append(float(loss.detach()))
        self.baseline_network.eval()
        return dict(steps=len(losses), mean_loss=float(np.mean(losses)), last_loss=losses[-1])

    def train_iteration(self):
        if self._inside_iteration:
            raise RuntimeError("An incomplete iteration must be restored from checkpoint")
        self._inside_iteration = True
        started = time.perf_counter()
        iteration = self.completed_iterations + 1
        self._cfr_iter = iteration - 1
        self._strategy_tables = [None, None]
        self._baseline_table = None
        traversal_seconds = fit_seconds = 0.0
        fits = []
        for player in range(2):
            clock = time.perf_counter()
            for _ in range(self.config["num_traversals"]):
                self._traverse(self.game.new_initial_state(), player, iteration)
                self.traversals_completed += 1
            traversal_seconds += time.perf_counter() - clock
            clock = time.perf_counter()
            self.networks[player] = DreamAdvantageNet().to(self.device)
            stats = self._fit_reservoir(self.networks[player], self.advantage_buffers[player],
                self.config["advantage_train_steps"], self.config["batch_size"])
            duration = time.perf_counter() - clock
            fit_seconds += duration
            self.advantage_gradient_steps += stats["steps"]
            fits.append(dict(player=player, fit_seconds=duration, **stats))
            self._strategy_tables[player] = None
            self.history[player].append(dict(iteration=iteration, state_dict=clone_weights(self.networks[player])))
        clock = time.perf_counter()
        baseline = self._fit_baseline()
        baseline_seconds = time.perf_counter() - clock
        self.baseline_gradient_steps += baseline["steps"]
        self.completed_iterations = iteration
        self._inside_iteration = False
        self._baseline_table = None
        return dict(iteration=iteration, alternating_player_updates=2 * iteration,
            nodes_touched=self.nodes_touched, decision_nodes_touched=self.decision_nodes_touched,
            chance_nodes_touched=self.chance_nodes_touched, terminal_nodes_touched=self.terminal_nodes_touched,
            traversals_completed=self.traversals_completed, traversal_seconds=traversal_seconds,
            advantage_fit_seconds=fit_seconds, baseline_fit_seconds=baseline_seconds,
            active_seconds=time.perf_counter() - started, advantage_fits=fits, baseline_fit=baseline,
            advantage_gradient_steps=self.advantage_gradient_steps,
            baseline_gradient_steps=self.baseline_gradient_steps,
            advantage_buffer_sizes=[len(b) for b in self.advantage_buffers],
            average_buffer_sizes=[len(b) for b in self.average_buffers],
            baseline_buffer_size=len(self.baseline_buffer), archive_sizes=[len(h) for h in self.history])

    def _check_boundary(self):
        if self._inside_iteration:
            raise RuntimeError("Only complete outer-iteration boundaries are supported")

    def exact_average_policy(self, checkpoint=None):
        """Exact own-reach behavioural form of the author's linear archive.

        Reuses SD-CFR's averaging derivation. For the first archived network,
        follow DREAM's exact-BR hand-vector API (the fitted model), not the
        inconsistent uniform shortcut in its single-observation API.
        """
        self._check_boundary()
        checkpoint = self.completed_iterations if checkpoint is None else int(checkpoint)
        if not 0 <= checkpoint <= self.completed_iterations:
            raise ValueError("Checkpoint outside archive")
        rng = capture_rng()
        try:
            numerator = np.zeros((len(self._keys), 3), np.float64)
            denominator = np.zeros(len(self._keys), np.float64)
            network = DreamAdvantageNet().to(self.device)
            catalog = self.table.catalog
            records = list(catalog.values()) if isinstance(catalog, dict) else list(catalog)
            for player in range(2):
                player_records = [r for r in records if r.player == player]
                for snapshot in self.history[player][:checkpoint]:
                    network.load_state_dict(snapshot["state_dict"])
                    probabilities = self._network_probabilities(network).astype(np.float64)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    for record in player_records:
                        reach = 1.0
                        for key, action in record.own_action_sequence:
                            reach *= probabilities[self.table.key_to_index[key], action]
                        index = self.table.key_to_index[record.key]
                        weight = snapshot["iteration"] * reach
                        numerator[index] += weight * probabilities[index]
                        denominator[index] += weight
            uniform = self.table.legal_masks.astype(np.float64)
            uniform /= uniform.sum(axis=1, keepdims=True)
            rows = np.divide(numerator, denominator[:, None], out=uniform,
                             where=denominator[:, None] > 0)
            return DreamTabularPolicy(self.game, dict(zip(self._keys, rows)))
        finally:
            restore_rng(rng)

    def fitted_average_policy(self):
        """Source AVRG_NET: fresh per-player nets and weighted MSE, isolated RNG."""
        self._check_boundary()
        rng = capture_rng()
        started = time.perf_counter()
        try:
            rows, fits = {}, []
            for player in range(2):
                network = DreamAverageNet().to(self.device)
                stats = self._fit_reservoir(network, self.average_buffers[player],
                    self.config["average_train_steps"], self.config["average_batch_size"], average=True)
                fits.append(dict(player=player, **stats))
                with torch.no_grad():
                    probs = torch.softmax(network(self._features, self._masks), -1).cpu().numpy().astype(np.float64)
                probs /= probs.sum(axis=1, keepdims=True)
                for key, index in self.table.key_to_index.items():
                    if key[0] == player:
                        rows[key] = probs[index]
            self.last_average_fit_stats = dict(fits=fits, seconds=time.perf_counter() - started,
                                               gradient_steps=sum(s["steps"] for s in fits))
            return DreamTabularPolicy(self.game, rows)
        finally:
            restore_rng(rng)

    def archive_state_dict(self):
        self._check_boundary()
        return dict(format="steinberger_dream_archive_v1", config=copy.deepcopy(self.config),
            seed=self.seed, completed_iterations=self.completed_iterations,
            information_keys=self._keys, table_fingerprint=self._table_fingerprint,
            history=self.history, author_commit=AUTHOR_COMMIT,
            weighting="linear_one_based_loaded_models")

    def state_dict(self):
        state = self.archive_state_dict()
        state.update(format="steinberger_dream_training_v1",
            nodes_touched=self.nodes_touched, decision_nodes_touched=self.decision_nodes_touched,
            chance_nodes_touched=self.chance_nodes_touched, terminal_nodes_touched=self.terminal_nodes_touched,
            traversals_completed=self.traversals_completed,
            advantage_gradient_steps=self.advantage_gradient_steps,
            baseline_gradient_steps=self.baseline_gradient_steps,
            networks=[n.state_dict() for n in self.networks],
            baseline_network=self.baseline_network.state_dict(),
            sampling_baseline=self.sampling_baseline.state_dict(),
            baseline_optimizer=self.baseline_optimizer.state_dict(),
            advantage_buffers=[b.state_dict() for b in self.advantage_buffers],
            average_buffers=[b.state_dict() for b in self.average_buffers],
            baseline_buffer=self.baseline_buffer.state_dict(), rng=capture_rng())
        return state

    def load_state_dict(self, state):
        if state.get("format") != "steinberger_dream_training_v1":
            raise ValueError("Not a full DREAM reference checkpoint")
        for key, value in (("config", self.config), ("seed", self.seed),
                           ("author_commit", AUTHOR_COMMIT), ("information_keys", self._keys),
                           ("table_fingerprint", self._table_fingerprint),
                           ("weighting", "linear_one_based_loaded_models")):
            if state.get(key) != value:
                raise ValueError(f"Checkpoint {key} differs")
        names = ("completed_iterations", "nodes_touched", "decision_nodes_touched", "chance_nodes_touched",
                 "terminal_nodes_touched", "traversals_completed", "advantage_gradient_steps",
                 "baseline_gradient_steps")
        for name in names:
            if not isinstance(state[name], int) or state[name] < 0:
                raise ValueError(f"Invalid counter {name}")
        completed = state["completed_iterations"]
        if state["traversals_completed"] != 2 * completed * self.config["num_traversals"]:
            raise ValueError("Checkpoint is not at a complete iteration")
        if state["nodes_touched"] != sum(state[k] for k in names[2:5]):
            raise ValueError("Node counters do not add up")
        for key in ("history", "networks", "advantage_buffers", "average_buffers"):
            if len(state[key]) != 2:
                raise ValueError(f"Checkpoint needs both players: {key}")
        for history in state["history"]:
            if [h["iteration"] for h in history] != list(range(1, completed + 1)):
                raise ValueError("Incomplete or misweighted archive")
        for network, weights in zip(self.networks, state["networks"]):
            network.load_state_dict(weights)
        self.baseline_network.load_state_dict(state["baseline_network"])
        self.sampling_baseline.load_state_dict(state["sampling_baseline"])
        self.baseline_optimizer.load_state_dict(state["baseline_optimizer"])
        for name in ("advantage_buffers", "average_buffers"):
            for replay, data in zip(getattr(self, name), state[name]):
                replay.load_state_dict(data)
                if replay.size and torch.any(replay.ids[:replay.size] >= len(self._keys)):
                    raise ValueError("Unknown information-set replay ID")
        self.baseline_buffer.load_state_dict(state["baseline_buffer"])
        for name in ("ids", "next_ids"):
            ids = getattr(self.baseline_buffer, name)[:len(self.baseline_buffer)]
            if torch.any(ids >= len(self._baseline_features)):
                raise ValueError("Unknown critic replay ID")
        for name in names:
            setattr(self, name, state[name])
        self.history = copy.deepcopy(state["history"])
        self._cfr_iter = max(0, completed - 1)
        self._inside_iteration = False
        self._strategy_tables = [None, None]
        self._baseline_table = None
        restore_rng(state["rng"])

    def fidelity_metadata(self):
        return dict(author_repository="https://github.com/EricSteinberger/DREAM",
            author_commit=AUTHOR_COMMIT, source_configuration="Leduc_DREAM.py + HYPERS.py + TrainingProfile.py",
            game=str(self.game), input_information_sets=len(self._keys),
            actor_input_size=int(self._features.shape[1]), critic_input_size=int(self._baseline_features.shape[1]),
            network_parameter_count=sum(p.numel() for p in self.networks[0].parameters()),
            baseline_parameter_count=sum(p.numel() for p in self.baseline_network.parameters()),
            table_fingerprint=self._table_fingerprint,
            implementation="Author DREAM on OpenSpiel; not a bitwise PokerRL rerun.",
            target="Terminal rewards /2.6; baseline-corrected outcome sampling; no extra own-policy reach factor.",
            replay="Author preincrement reservoir acceptance; floating importance labels / last accepted label.",
            critic="Shared P0-value critic with both private hands; stored next strategy; persistent Adam.",
            initialization="Uniform policies throughout first outer iteration; separate initial LA sampling critic.",
            optimizer="Torch 1.5-compatible scalar Adam, fresh advantage/average moments; persistent critic moments.",
            archive="All post-fit networks weighted 1..T; exact own-reach mixture follows author exact-BR API.",
            source_api_resolution="First archived model uses fitted weights consistently, matching author hand-vector BR API.",
            average_policy="Per-player source AVRG_NET weighted MSE; fresh fit; training RNG restored afterwards.",
            terminal_adapter="Terminal next-Q is skipped: source target masks it to zero.",
            checkpoint_fixes="Save circular replay position, importance normalizers, critic Adam, RNG and complete archive.",
            random_streams="OpenSpiel chance draws and collapsed workers differ from native PokerRL random streams.",
            recording="Evaluation cadence and active-time budget are local choices, not author stopping criteria.",
            iterations="One outer iteration updates both players; alternating-update count is twice this.",
            nodes_touched="Explicit OpenSpiel training decision, chance and terminal nodes; evaluation excluded.",
            comparison_units="Exploitability=NashConv/2 in antes/game; 1000 times this is mA/game.")
