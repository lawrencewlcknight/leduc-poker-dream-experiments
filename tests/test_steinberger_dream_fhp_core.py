"""FHP neural semantics and optional pinned native network parity checks.

Set STEINBERGER_DREAM_ROOT to the author checkout. The oracle loads only the
released neural files, avoiding gym, Ray, and platform-specific poker DLLs.
The builder fixture independently represents the 79 public features and
rank-major, lexicographically indexed two-card ranges of Flop3Holdem.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dream_poker.steinberger_dream_fhp_core import (
    ACTOR_FEATURE_SIZE, BASELINE_FEATURE_SIZE, PUBLIC_FEATURE_SIZE,
    DreamFHPAdvantageNet, DreamFHPBaselineNet, DreamFHPCardEmbedding,
    make_adam,
)


def native_range_lut():
    """Formula used by the author's lib_luts get_idx_from_2cards(c0,c1,0)."""
    lut = np.empty((1326, 2), dtype=np.int64)
    for first in range(51):
        for second in range(first + 1, 52):
            index = first * (103 - first) // 2 + second - first - 1
            lut[index] = first, second
    return lut


def feature_batch(baseline=False):
    public = torch.linspace(-1., 1., 8 * PUBLIC_FEATURE_SIZE).reshape(8, PUBLIC_FEATURE_SIZE)
    public[:, 22:31] = -127
    board_cards = torch.tensor([[0, 9, 51], [4, 20, 46], [7, 10, 33], [16, 22, 41]])
    public[4:, 22:31] = torch.stack(
        [board_cards // 4, board_cards % 4, board_cards], dim=-1).reshape(4, 9)
    private = torch.tensor([0, 50, 51, 100, 500, 1000, 1300, 1325]).reshape(-1, 1)
    if baseline:
        # Exercise hidden hands in both seats, including both hidden together.
        private = private.clone()
        private[2] = 8888
        private[7] = 8888
        other = torch.tensor([1325, 500, 5, 51, 8888, 900, 1, 8888]).reshape(-1, 1)
        features = torch.cat([private, other, public], dim=1)
    else:
        features = torch.cat([private, public], dim=1)
    masks = torch.tensor([[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]] * 2,
                         dtype=torch.float32)
    return features, masks


class DreamFHPCoreTest(unittest.TestCase):
    def test_all_private_ranges_and_missing_flop(self):
        embedding = DreamFHPCardEmbedding(64)
        public = torch.zeros(1326, PUBLIC_FEATURE_SIZE)
        public[:, 22:31] = -127
        values = embedding(public, torch.arange(1326))
        expected_cards = torch.from_numpy(native_range_lut())
        torch.testing.assert_close(embedding._range_idx_to_cards, expected_cards, atol=0, rtol=0)
        private = embedding.card_embs[0]
        expected_private = (
            private.rank(expected_cards // 4)
            + private.card(expected_cards)
            + private.suit(expected_cards % 4)).sum(1)
        torch.testing.assert_close(values[:, :64], expected_private)
        torch.testing.assert_close(values[:, 64:], torch.zeros(1326, 64), atol=0, rtol=0)
        self.assertEqual(set(embedding.state_dict()), {
            f"card_embs.{group}.{kind}.weight"
            for group in range(2) for kind in ("rank", "suit", "card")})

    def test_board_embedding_uses_all_three_rank_suit_card_fields(self):
        embedding = DreamFHPCardEmbedding(3)
        with torch.no_grad():
            flop = embedding.card_embs[1]
            flop.rank.weight.copy_(torch.arange(13).unsqueeze(1).expand(-1, 3))
            flop.suit.weight.copy_(100 * torch.arange(4).unsqueeze(1).expand(-1, 3))
            flop.card.weight.copy_(10000 * torch.arange(52).unsqueeze(1).expand(-1, 3))
        public = torch.zeros(1, PUBLIC_FEATURE_SIZE)
        public[:, 22:31] = torch.tensor([0, 1, 1, 7, 2, 30, 12, 3, 51])
        values = embedding(public, torch.tensor([51]))[:, 3:]
        expected = torch.full((1, 3), 19 + 600 + 820000, dtype=torch.float32)
        torch.testing.assert_close(values, expected, atol=0, rtol=0)
        public[:, 22:31] = public[:, 22:31].reshape(1, 3, 3).flip(1).reshape(1, 9)
        torch.testing.assert_close(embedding(public, torch.tensor([51]))[:, 3:],
                                   expected, atol=0, rtol=0)

    def test_dimensions_masking_and_gradients(self):
        for baseline in (False, True):
            with self.subTest(baseline=baseline):
                net = DreamFHPBaselineNet() if baseline else DreamFHPAdvantageNet()
                features, masks = feature_batch(baseline)
                self.assertEqual(features.shape[1], BASELINE_FEATURE_SIZE if baseline else ACTOR_FEATURE_SIZE)
                self.assertEqual(net._mpm.history_1.in_features, 70)
                self.assertEqual(net._mpm.cards_fc_1.in_features, 256 if baseline else 128)
                self.assertEqual(net._mpm.cards_fc_1.out_features, 192)
                values = net(features=features, masks=masks)
                self.assertEqual(tuple(values.shape), (8, 3))
                self.assertTrue(torch.isfinite(values).all())
                torch.testing.assert_close(values[masks == 0], torch.zeros_like(values[masks == 0]))
                values.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in net.parameters()))
                with self.assertRaisesRegex(ValueError, "packed FHP"):
                    net(features[:, :-1], masks)


def load_native_module(root, name, relative_path):
    spec = importlib.util.spec_from_file_location(name, root / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.environ.get("STEINBERGER_DREAM_ROOT"), "Native DREAM oracle not configured")
class NativeDreamFHPNetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["STEINBERGER_DREAM_ROOT"]).resolve()
        if not (root / "PokerRL/rl/neural/DuelingQNet.py").is_file():
            raise AssertionError(f"DREAM checkout missing native networks: {root}")
        neural = Path("PokerRL/rl/neural")
        card = load_native_module(root, "_dream_fhp_native_cards", neural / "CardEmbedding.py")
        norm = load_native_module(root, "_dream_fhp_native_norm", neural / "LayerNorm.py")
        # Restore every module after loading: this oracle must not shadow a real
        # PokerRL installation used by another test in the same interpreter.
        modules = {name: ModuleType(name) for name in ("PokerRL", "PokerRL.rl", "PokerRL.rl.neural")}
        modules.update({"PokerRL.rl.neural.CardEmbedding": card,
                        "PokerRL.rl.neural.LayerNorm": norm})
        with patch.dict(sys.modules, modules):
            actor = load_native_module(root, "_dream_fhp_native_body", neural / "MainPokerModuleFLAT.py")
            baseline = load_native_module(
                root, "_dream_fhp_native_baseline",
                "DREAM_and_DeepCFR/workers/la/sampling_algorithms/MainPokerModuleFLAT_Baseline.py")
        dueling = load_native_module(root, "_dream_fhp_native_dueling", neural / "DuelingQNet.py")
        cls.native_classes = dueling.DuelingQNet, dueling.DuelingQArgs
        cls.argument_classes = actor.MPMArgsFLAT, baseline.MPMArgsFLAT_Baseline
        cls.builder = SimpleNamespace(
            N_ACTIONS=3, pub_obs_size=79, obs_board_idxs=list(range(22, 31)), obs_size_board=9,
            rules=SimpleNamespace(ALL_ROUNDS_LIST=[0, 1], N_HOLE_CARDS=2,
                                  N_RANKS=13, N_SUITS=4, SUITS_MATTER=True),
            lut_holder=SimpleNamespace(
                LUT_IDX_2_HOLE_CARDS=native_range_lut(),
                LUT_1DCARD_2_2DCARD=np.array([(i // 4, i % 4) for i in range(52)]),
                DICT_LUT_CARDS_DEALT_IN_TRANSITION_TO={0: 0, 1: 3}),
        )
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def check_network(self, baseline, *, deep=True, normalize=True, dropout=0.):
        NativeNet, NativeArgs = self.native_classes
        args = self.argument_classes[int(baseline)](
            deep=deep, dim=64, normalize=normalize, dropout=dropout)
        torch.manual_seed(991)
        native = NativeNet(self.builder, NativeArgs(64, args), torch.device("cpu"))
        torch.manual_seed(991)
        port_class = DreamFHPBaselineNet if baseline else DreamFHPAdvantageNet
        port = port_class(dim=64, deep=deep, normalize=normalize, dropout=dropout)
        self.assertEqual(list(native.state_dict()), list(port.state_dict()))
        for name, value in native.state_dict().items():
            torch.testing.assert_close(value, port.state_dict()[name], atol=0, rtol=0, msg=name)
        # Strict native checkpoint loading also verifies no persistent LUT key.
        port.load_state_dict(native.state_dict(), strict=True)
        features, masks = feature_batch(baseline)
        ranges = features[:, 0].long()
        if baseline:
            ranges = ranges * 10000 + features[:, 1].long()
        torch.manual_seed(123)
        expected = native(features[:, 2 if baseline else 1:], ranges, masks)
        torch.manual_seed(123)
        actual = port(features, masks)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        targets = torch.linspace(-.3, .9, 24).reshape(8, 3)
        weights = torch.linspace(.125, 5.25, 8).reshape(8, 1)
        (weights * (expected - targets) ** 2).mean().backward()
        (weights * (actual - targets) ** 2).mean().backward()
        for name, parameter in native.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(port.named_parameters())[name].grad,
                                       atol=0, rtol=0, msg=name)
        torch.nn.utils.clip_grad_norm_(native.parameters(), 10., foreach=False)
        torch.nn.utils.clip_grad_norm_(port.parameters(), 10., foreach=False)
        make_adam(port.parameters()).step()
        for name, parameter in native.named_parameters():
            gradient = parameter.grad
            first = torch.zeros_like(gradient).mul_(.9).add_(gradient, alpha=1. - .9)
            second = torch.zeros_like(gradient).mul_(.999).addcmul_(gradient, gradient, value=1. - .999)
            denominator = second.sqrt().div_((1. - .999) ** .5).add_(1e-8)
            expected_parameter = parameter.detach().clone().addcdiv_(
                first, denominator, value=-.001 / (1. - .9))
            torch.testing.assert_close(dict(port.named_parameters())[name], expected_parameter,
                                       atol=3e-8, rtol=1e-7, msg=name)

    def test_actor_initialization_outputs_gradients_and_update(self):
        self.check_network(False)

    def test_privileged_baseline_initialization_outputs_gradients_and_update(self):
        self.check_network(True)

    def test_optional_shallow_and_unnormalized_dropout_branches(self):
        for baseline in (False, True):
            with self.subTest(baseline=baseline, deep=False):
                self.check_network(baseline, deep=False)
            with self.subTest(baseline=baseline, normalize=False, dropout=.2):
                self.check_network(baseline, normalize=False, dropout=.2)


if __name__ == "__main__":
    unittest.main()
