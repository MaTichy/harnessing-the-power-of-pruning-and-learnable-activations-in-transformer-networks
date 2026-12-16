"""Small deterministic CPU checks. No image files or checkpoints are needed."""

import csv
import unittest
from pathlib import Path

import torch

from src.model import Rational, SimpleViT


class ActivationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_rational_and_gradients(self):
        f = Rational().double()
        # abs(Q(x)) has a cusp at zero. Check the value there separately
        # and use an even grid for central differences on the smooth regions.
        zero = torch.zeros((), dtype=torch.float64)
        torch.testing.assert_close(f(zero), f.coeff_numerator[0])
        x = torch.linspace(-2, 2, 20, dtype=torch.float64, requires_grad=True)
        p = sum(a * x**i for i, a in enumerate(f.coeff_numerator))
        q = sum(b * x**i for i, b in enumerate(f.coeff_denominator, 1))
        torch.testing.assert_close(f(x), p / (1 + q.abs()))
        self.assertTrue(torch.autograd.gradcheck(f, (x,)))

    def test_classifiers(self):
        images = torch.randn(4, 3, 16, 20)
        counts = {}
        for name in ("relu", "gelu", "silu", "rational"):
            with self.subTest(name=name):
                torch.manual_seed(42)
                net = SimpleViT(name)
                logits = net(images)
                self.assertEqual(logits.shape, (4, 10))
                self.assertTrue(torch.isfinite(logits).all())
                logits.square().mean().backward()
                for key, param in net.named_parameters():
                    self.assertIsNotNone(param.grad, key)
                    self.assertTrue(torch.isfinite(param.grad).all(), key)
                for _, feedforward in net.transformer.layers:
                    self.assertIs(feedforward.net[2], net.activation)
                counts[name] = sum(p.numel() for p in net.parameters())
        self.assertEqual(counts["rational"] - counts["gelu"], 8)

    def test_dataset_comparisons(self):
        path = Path(__file__).resolve().parents[1] / "results" / "table-4-2.csv"
        with path.open(newline="") as stream:
            data = list(csv.DictReader(stream))
        self.assertEqual(len(data), 16)
        gaps = {}
        for dataset in ("Fashion-MNIST", "CIFAR-10", "SVHN", "Imagenette"):
            scores = {
                r["activation"]: float(r["validation_accuracy"])
                for r in data
                if r["dataset"] == dataset
            }
            self.assertEqual(set(scores), {"GELU", "ReLU", "SiLU", "Rational"})
            rational = scores.pop("Rational")
            gaps[dataset] = round(100 * (rational - max(scores.values())), 1)
        self.assertEqual(
            gaps,
            {"Fashion-MNIST": 0.9, "CIFAR-10": 2.7, "SVHN": -0.2, "Imagenette": 4.9},
        )

    def test_invalid_images(self):
        with self.assertRaises(ValueError):
            SimpleViT()(torch.zeros(2, 3, 15, 16))
        with self.assertRaises(ValueError):
            SimpleViT(activation="unknown")
