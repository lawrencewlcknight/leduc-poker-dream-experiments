"""DREAM neural semantics and optional pinned native output/gradient oracle.

Set STEINBERGER_DREAM_ROOT to the pinned DREAM checkout to enable native tests.
The author checkout is only a test dependency; production uses neither PokerRL
nor its optional distributed training dependencies.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from dream_poker.steinberger_dream_core import (
    DreamAdvantageNet, DreamAverageNet, DreamBaselineNet, DreamCardEmbedding,
    DreamLayerNorm, make_adam, regret_matching, weighted_regret_loss,
)


def feature_batch(baseline=False):
    public = torch.linspace(-1., 1., 8 * 57).reshape(8, 57)
    public[:, 22:25] = -127
    public[4:, 22] = torch.tensor([0, 1, 2, 1])
    private = torch.tensor([0, 1, 2, 3, 4, 5, 1, 2]).reshape(-1, 1)
    if baseline:
        # Include the native hidden-hand sentinel, although normal DREAM sees both.
        other = torch.tensor([3, 2, 1, 0, 8888, 2, 5, 8888]).reshape(-1, 1)
        features = torch.cat([private, other, public], dim=1)
    else:
        features = torch.cat([private, public], dim=1)
    masks = torch.tensor([[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]] * 2,
                         dtype=torch.float32)
    return features, masks


class DreamCoreTest(unittest.TestCase):
    def test_sample_std_normalization_and_trainable_affine(self):
        norm = DreamLayerNorm(3)
        x = torch.tensor([[1., 2., 4.], [-1., 0., 1.]])
        expected = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
        torch.testing.assert_close(norm(x), expected, atol=0, rtol=0)
        self.assertEqual(list(dict(norm.named_parameters())), ["a", "b"])
        self.assertFalse(torch.allclose(norm(x), torch.nn.functional.layer_norm(x, (3,))))

    def test_rank_only_embedding_and_missing_board(self):
        embedding = DreamCardEmbedding(64)
        public = torch.zeros(6, 57)
        public[:, 22:25] = -127
        values = embedding(public, torch.arange(6))
        for first in (0, 2, 4):
            torch.testing.assert_close(values[first], values[first + 1], atol=0, rtol=0)
        torch.testing.assert_close(values[:, 64:], torch.zeros(6, 64), atol=0, rtol=0)
        self.assertEqual(set(dict(embedding.named_parameters())),
                         {"card_embs.0.rank.weight", "card_embs.1.rank.weight"})

    def test_dueling_values_and_average_logits_mask_illegal_actions(self):
        features, masks = feature_batch()
        advantage = DreamAdvantageNet()(features, masks)
        self.assertTrue(torch.isfinite(advantage).all())
        torch.testing.assert_close(advantage[masks == 0], torch.zeros_like(advantage[masks == 0]))
        logits = DreamAverageNet()(features, masks)
        torch.testing.assert_close(logits[masks == 0], torch.full_like(logits[masks == 0], -10e20))
        probs = logits.softmax(-1)
        torch.testing.assert_close(probs.sum(-1), torch.ones(8))
        torch.testing.assert_close(probs[masks == 0], torch.zeros_like(probs[masks == 0]))

    def test_regret_matching_raw_legal_argmax_fallback(self):
        regrets = torch.tensor([[99., -2., -1.], [8., 1., 3.], [-2., -2., -3.]])
        masks = torch.tensor([[0., 1., 1.], [0., 1., 1.], [1., 1., 0.]])
        expected = torch.tensor([[0., 0., 1.], [0., .25, .75], [1., 0., 0.]])
        torch.testing.assert_close(regret_matching(regrets, masks), expected, atol=0, rtol=0)

    def test_loss_retains_importance_weights_below_one_and_nonintegers(self):
        predictions = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        targets = torch.zeros_like(predictions)
        weights = torch.tensor([.125, 3.25])
        expected = ((predictions[0] ** 2).sum() * .125
                    + (predictions[1] ** 2).sum() * 3.25) / 6
        torch.testing.assert_close(weighted_regret_loss(predictions, targets, weights), expected)

    def test_adam_matches_torch_15_bias_correction_equations(self):
        # Original CPU Adam: sqrt(v)/sqrt(1-beta2**t)+eps, lr/(1-beta1**t).
        initial = torch.tensor([1., -3., .25], dtype=torch.float64)
        parameter = torch.nn.Parameter(initial.clone())
        optimizer = make_adam([parameter])
        reference, first, second = initial.clone(), torch.zeros_like(initial), torch.zeros_like(initial)
        for step, gradient in enumerate(([2., -.5, .01], [-3., .7, 0.], [.01, -4., 2.]), 1):
            gradient = torch.tensor(gradient, dtype=torch.float64)
            parameter.grad = gradient.clone()
            optimizer.step()
            first.mul_(.9).add_(gradient, alpha=.1)
            second.mul_(.999).addcmul_(gradient, gradient, value=.001)
            denominator = second.sqrt().div_((1 - .999 ** step) ** .5).add_(1e-8)
            reference.addcdiv_(first, denominator, value=-.001 / (1 - .9 ** step))
            torch.testing.assert_close(parameter, reference, atol=1e-15, rtol=1e-15)


@unittest.skipUnless(os.environ.get("STEINBERGER_DREAM_ROOT"), "Native DREAM oracle not configured")
class NativeDreamNetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["STEINBERGER_DREAM_ROOT"]).resolve()
        if not (root / "PokerRL").is_dir():
            raise AssertionError(f"DREAM checkout missing vendored PokerRL: {root}")
        sys.path.insert(0, str(root))
        try:
            from PokerRL.game.games import StandardLeduc
            from PokerRL.game.poker_env_args import LimitPokerEnvArgs
            from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder
            from PokerRL.rl.neural.DuelingQNet import DuelingQNet, DuelingQArgs
            from PokerRL.rl.neural.AvrgStrategyNet import AvrgStrategyNet, AvrgNetArgs
            from PokerRL.rl.neural.MainPokerModuleFLAT import MPMArgsFLAT
            from DREAM_and_DeepCFR.workers.la.sampling_algorithms.MainPokerModuleFLAT_Baseline import MPMArgsFLAT_Baseline
        finally:
            sys.path.pop(0)
        cls.builder = FlatLimitPokerEnvBuilder(
            env_cls=StandardLeduc, env_args=LimitPokerEnvArgs(n_seats=2))
        cls.native_classes = DuelingQNet, DuelingQArgs, AvrgStrategyNet, AvrgNetArgs
        cls.args_classes = MPMArgsFLAT, MPMArgsFLAT_Baseline
        torch.set_num_threads(1)

    def check_network(self, kind, deep=True):
        DuelingQNet, DuelingQArgs, AvrgStrategyNet, AvrgNetArgs = self.native_classes
        baseline = kind == "baseline"
        argument_class = self.args_classes[int(baseline)]
        arguments = argument_class(deep=deep, dim=64, normalize=True, dropout=0.)
        device = torch.device("cpu")
        torch.manual_seed(991)
        if kind == "average":
            native = AvrgStrategyNet(AvrgNetArgs(arguments, 64), self.builder, device)
            port_class = DreamAverageNet
        else:
            native = DuelingQNet(self.builder, DuelingQArgs(64, arguments), device)
            port_class = DreamBaselineNet if baseline else DreamAdvantageNet
        torch.manual_seed(991)
        port = port_class(dim=64, deep=deep)
        self.assertEqual(list(native.state_dict()), list(port.state_dict()))
        for name, value in native.state_dict().items():
            torch.testing.assert_close(value, port.state_dict()[name], atol=0, rtol=0, msg=name)
        features, masks = feature_batch(baseline)
        offset = 2 if baseline else 1
        ranges = features[:, 0].long()
        if baseline:
            ranges = ranges * 10000 + features[:, 1].long()
        expected = native(features[:, offset:], ranges, masks)
        actual = port(features, masks)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if kind == "average":
            expected, actual = expected.softmax(-1), actual.softmax(-1)
        targets = torch.linspace(-.3, .9, 24).reshape(8, 3)
        weights = torch.linspace(.125, 5.25, 8).reshape(8, 1)
        (weights * (expected - targets) ** 2).mean().backward()
        (weights * (actual - targets) ** 2).mean().backward()
        for name, parameter in native.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(port.named_parameters())[name].grad,
                                       atol=0, rtol=0, msg=name)
        # The release clips the full network gradient before single-tensor Adam.
        # Compare the modern scalar kernel to Torch 1.5's explicit first step.
        torch.nn.utils.clip_grad_norm_(native.parameters(), 10., foreach=False)
        torch.nn.utils.clip_grad_norm_(port.parameters(), 10., foreach=False)
        optimizer = make_adam(port.parameters())
        optimizer.step()
        for name, parameter in native.named_parameters():
            gradient = parameter.grad
            first = torch.zeros_like(gradient).mul_(.9).add_(gradient, alpha=1. - .9)
            second = torch.zeros_like(gradient).mul_(.999).addcmul_(gradient, gradient, value=1. - .999)
            denominator = second.sqrt().div_((1. - .999) ** .5).add_(1e-8)
            expected_parameter = parameter.detach().clone().addcdiv_(
                first, denominator, value=-.001 / (1. - .9))
            # Modern Adam uses lerp for the first moment; allow its float32 ULP.
            torch.testing.assert_close(dict(port.named_parameters())[name], expected_parameter,
                                       atol=3e-8, rtol=1e-7, msg=name)

    def test_production_advantage_initialization_outputs_and_gradients(self):
        self.check_network("advantage")

    def test_production_privileged_baseline_initialization_outputs_and_gradients(self):
        self.check_network("baseline")

    def test_production_average_initialization_outputs_and_gradients(self):
        self.check_network("average")

    def test_optional_shallow_branches_match_source(self):
        for kind in ("advantage", "baseline", "average"):
            with self.subTest(kind=kind):
                self.check_network(kind, deep=False)


if __name__ == "__main__":
    unittest.main()
