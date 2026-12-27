"""Numerical contracts shared by several lessons. Run with unittest discover."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from labs import (
    boxoffice,
    canvas,
    decoder,
    frozen,
    image_checks,
    images,
    inference,
    large,
    memorisation,
    metrics,
    mixtures,
    modern_checks,
    open_chat,
    picture_study,
    practice,
    runs,
    scaling,
    scenes,
    train_scene,
)


class LanguageTests(unittest.TestCase):
    def test_wrong_axis_can_have_the_right_shape(self):
        def across_times(x, gain, eps):
            return gain * x / (x.square().mean(-2, keepdim=True) + eps).sqrt()

        with self.assertRaises(AssertionError):
            practice.attempt(modern_checks.rms, across_times)

        def unfinished(*args):
            raise NotImplementedError("Exercise 1.1")

        with redirect_stdout(io.StringIO()):
            self.assertFalse(practice.attempt(modern_checks.rms, unfinished))

    def test_cache_per_chunk_matches_one_pass(self):
        with torch.no_grad(), practice.seeded():
            ids = torch.randint(65, (2, 11))
            for rotary in [False, True]:
                model = decoder.Decoder(
                    decoder.Config(rotary=rotary, kv_heads=1)
                ).eval()
                full = model(ids)
                pieces = []
                state = None
                for chunk in ids.split([3, 1, 5, 2], dim=1):
                    out, state = model(chunk, state, cache=True)
                    pieces.append(out)
                torch.testing.assert_close(
                    torch.cat(pieces, dim=1), full, atol=2e-6, rtol=1e-5
                )
                # A different prompt must be independent of this caller's cache.
                shorter = model(ids[:, :4])
                torch.testing.assert_close(shorter, full[:, :4], atol=2e-6, rtol=1e-5)

    def test_target_shift_at_shard_boundary_and_after_resume(self):
        arrays = [np.arange(4), np.arange(4, 7), np.arange(7, 13)]
        pairs = list(large.sequence(arrays, 2, 3))
        self.assertEqual(len(pairs), 2)
        for i, (xs, ys) in enumerate(pairs):
            self.assertEqual(ys.flatten().tolist(), list(range(6 * i + 1, 6 * i + 7)))
            torch.testing.assert_close(xs + 1, ys)
        again = next(large.sequence(arrays, 2, 3, start=6))
        torch.testing.assert_close(again, pairs[1])

    def test_scaling_grid_is_paired(self):
        y = scaling.landscape()
        self.assertEqual(
            y.shape, (len(runs.BUDGETS), len(runs.WIDTHS), len(runs.SEEDS))
        )
        self.assertTrue(np.isfinite(y).all())
        costs = np.array([1, 2, 4, 16])
        np.testing.assert_allclose(
            scaling.power_fit(costs, 1 + 3 * costs**-0.25, 1), (3, 0.25)
        )

    def test_held_out_names_take_priority_over_repeated_rows(self):
        train, dev, test = mixtures.separate(
            ["emma", "ella", "ella", "evie", "anna"],
            ["emma", "emma", "evie"],
            ["evie", "evie"],
        )
        self.assertEqual((train, dev, test), (["anna", "ella"], ["emma"], ["evie"]))

    def test_generation_counts_timeouts_and_masks_the_left_padding(self):
        class CharacterTokenizer:
            eos_token_id = 0

            def encode(self, text, add_special_tokens=False):
                return list(text.encode())

            def decode(self, ids):
                return bytes(ids).decode()

        pairs = [(2, 4), (11, 12), (6, 2), (3, 6)]

        def generate(input_ids, attention_mask, **options):
            self.assertTrue(attention_mask[:, -1].all())
            self.assertTrue((attention_mask[0, :2] == 0).all())
            self.assertTrue(attention_mask[1].all())
            self.assertEqual(options["max_new_tokens"], 12)
            data = [b" 6 tickets", b"22 tickets", b"total 8", b" 9 tickets  "]
            answers = torch.tensor([list(s.ljust(12, b"\0")) for s in data])
            return torch.cat((input_ids, answers), dim=1)

        model = SimpleNamespace(eval=lambda: None, generate=generate)
        with patch.object(open_chat, "provided_answers", return_value={}):
            result = open_chat.evaluate(
                model, CharacterTokenizer(), pairs, "cpu", "sft"
            )
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["stopped"], 0.75)
        self.assertEqual(result["formatted"], 0.5)
        self.assertEqual(result["direct_exact"], 0.25)

    def test_supplied_completions_include_stop_and_weight_each_token(self):
        def uniform(input_ids, use_cache):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 128))

        tok = SimpleNamespace(eos_token_id=0, encode=lambda s, **kw: list(s.encode()))
        pairs = [(1, 2)] * 6 + [(6, 12)]  # A different length in a final short batch.
        result = open_chat.provided_answers(uniform, tok, pairs, "cpu")
        n_targets = sum(len(f" {a + b} tickets") + 1 for a, b in pairs)
        self.assertEqual(result["total_tokens"], n_targets)
        self.assertAlmostEqual(result["nll"], np.log(128), places=5)
        self.assertEqual(result["prefer"], 0)  # " total 3" is shorter.

    def test_completion_scores_count_targets_once(self):
        # The first reply has one token. The second has three. No prompt loss.
        with practice.seeded():
            logits = torch.randn(2, 5, 7, requires_grad=True)
            ids = torch.randint(7, (2, 5))
        starts, ends = torch.tensor([3, 1]), torch.tensor([4, 4])
        loss = boxoffice.completion_loss(logits, ids, starts, ends)
        pred = torch.cat((logits[0, 2:3], logits[1, :3]))
        truth = torch.cat((ids[0, 3:4], ids[1, 1:4]))
        torch.testing.assert_close(loss, F.cross_entropy(pred, truth))
        grad = torch.autograd.grad(loss, logits)[0]
        self.assertEqual(
            grad.abs().sum(-1).ne(0).tolist(),
            [[False, False, True, False, False], [True, True, True, False, False]],
        )

    def test_ticket_groups_and_invalid_answers(self):
        families = [
            {tuple(sorted(p)) for p in boxoffice.cases(k)}
            for k in ("train", "dev", "test")
        ]
        self.assertEqual([len(s) for s in families], [100, 18, 18])
        self.assertEqual(len(set.union(*families)), 136)
        self.assertEqual(boxoffice.split_answer("2 tickets <end>"), (2, "direct"))
        self.assertEqual(boxoffice.split_answer("2 tickets <end> more"), (None, None))

    def test_rejection_recovers_target_including_zero_draft_mass(self):
        target = torch.tensor([0.15, 0.10, 0.0, 0.75])
        draft = torch.tensor([0.40, 0.0, 0.30, 0.30])
        accepted = draft * inference.accept_prob(target, draft)
        recovered = accepted + (1 - accepted.sum()) * inference.residual(target, draft)
        torch.testing.assert_close(recovered, target)
        with self.assertRaises(ValueError):
            inference.residual(target, target)

    def test_packing_and_capacity(self):
        all_codes = torch.arange(-8, 8, dtype=torch.int8)
        packed = inference.pack(all_codes)
        self.assertEqual(packed.numel(), 8)
        torch.testing.assert_close(inference.unpack(packed), all_codes)
        pages = inference.Pages(3, 4)
        pages.append("a", 5)
        pages.append("b", 4)
        old = pages.locate("a", 4)
        with self.assertRaises(MemoryError):
            pages.append("a", 4)
        self.assertEqual(pages.length["a"], 5)
        pages.finish("b")
        pages.append("a", 4)
        self.assertEqual(old, pages.locate("a", 4))


class ImageTests(unittest.TestCase):
    def test_gradient_clipping_then_sampling_average(self):
        with practice.seeded():
            image_checks.advance(canvas.advance)

        def premature_average(live, avg, opt, loss, share):
            with torch.no_grad():
                for a, w in zip(avg.parameters(), live.parameters(), strict=True):
                    a.lerp_(w, share)
            canvas.advance(live, avg, opt, loss, 0.0)

        with practice.seeded(), self.assertRaisesRegex(AssertionError, "new weight"):
            image_checks.advance(premature_average)

    def test_redraws_hold_the_caption_and_noise_fixed(self):
        training, sets = memorisation.study_sets()
        (seen, labels), (fresh, repeated), (_, dev) = sets
        self.assertEqual(len(training[0]), 100)
        self.assertEqual([len(x) for x, _ in sets], [76, 76, 76])
        torch.testing.assert_close(labels, repeated)
        self.assertTrue((seen - fresh).abs().flatten(1).sum(1).gt(0).all())
        self.assertFalse((labels[:, None] == dev[None]).all(-1).any())

        def zero(state, clock, words):
            return torch.zeros_like(state)

        same_case = [sets[0], sets[0]]
        left, right = memorisation.compare(zero, same_case)
        self.assertEqual(left, right)
        self.assertEqual(memorisation.compare(zero, same_case), [left, right])

    def test_both_clocks_and_last_denoising_step(self):
        x = torch.tensor([[[[0.25]]], [[[-0.5]]]])
        z = torch.ones_like(x)
        clock = torch.tensor([0.0, 1.0])
        for kind in ["noise", "flow"]:
            state, _ = images.example(x, z, clock, kind)
            torch.testing.assert_close(state[0], z[0])
            torch.testing.assert_close(state[1], x[1])
        a, b = images.coefficients(torch.tensor(0.65))
        clean, zero = images.coefficients(torch.tensor(1.0))
        for eta in [0.0, 1.0]:
            result = images.noise_step(
                a * x + b * z, z, a, b, clean, zero, eta, 100 * z
            )
            torch.testing.assert_close(result, x)

    def test_heun_integrates_linear_time_velocity(self):
        start = torch.ones(3, 2)

        def velocity(state, t):
            return 2 * t[:, None].expand_as(state)

        torch.testing.assert_close(
            images.integrate(velocity, start, 3, method="heun"), 2 * start
        )

    def test_disjoint_scene_groups(self):
        seen = set()
        for split, count in (("train", 57), ("dev", 10), ("test", 11)):
            keys = {tuple(sorted(scenes.order(q))) for q in scenes.captions(split)}
            self.assertEqual(len(keys), count)
            self.assertFalse(keys & seen)
            seen.update(keys)
        self.assertEqual(len(seen), 78)

    def test_rank_deficient_distance_and_pairing(self):
        with practice.seeded():
            x = torch.randn(7, 3, dtype=torch.float64)
            y = torch.randn(8, 3, dtype=torch.float64)
        # Zero padding features changes the numerical method but not the distance.
        d = metrics.frechet(x, y)
        torch.testing.assert_close(
            metrics.frechet(F.pad(x, (0, 20)), F.pad(y, (0, 20))), d
        )
        torch.testing.assert_close(metrics.frechet(x, x.flip(0)), torch.zeros_like(d))
        self.assertEqual(metrics.paired_interval([4, 5], [2, 3], repeats=20), (2, 2, 2))

    def test_ballot_requires_exactly_one_choice_per_id(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "key.csv").write_text("item,left\n1,teacher\n2,student\n")
            votes = folder / "votes.csv"
            for data in ["1,A\n", "1,A\n1,B\n", "1,\n2,B\n"]:
                votes.write_text("item,choice\n" + data)
                with self.assertRaises(ValueError):
                    picture_study.summary(folder, votes)
            votes.write_text("item,choice\n1,tie\n2,tie\n")
            with redirect_stdout(io.StringIO()) as output:
                picture_study.summary(folder, votes)
            self.assertIn("No decisive votes", output.getvalue())

    def test_latent_layout_and_precision(self):
        with practice.seeded():
            z = torch.randn(3, 32, 8, 8)
        torch.testing.assert_close(frozen.unpack(frozen.pack(z)), z, atol=0, rtol=0)
        torch.testing.assert_close(
            frozen.from_bits(frozen.as_bits(z)), z.bfloat16().float(), atol=0, rtol=0
        )

    def test_resume_and_transfer(self):
        plan = train_scene.Plan(
            steps=4, interval=3, width=16, depth=1, heads=2, sample_steps=1, batch=2
        )
        with tempfile.TemporaryDirectory() as work, redirect_stdout(io.StringIO()):
            path = Path(work)
            cache = TinyCache()
            ref, _ = train_scene.train(cache, path / "control", plan)
            run = path / "split"
            with (
                patch.object(
                    train_scene, "training_batch", side_effect=KeyboardInterrupt
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                train_scene.train(cache, run, plan)
            train_scene.train(cache, run, plan, stop_after=2)
            with self.assertRaises(ValueError):
                train_scene.train(cache, run, replace(plan, seed=13))
            actual, _ = train_scene.train(cache, run, plan)
            torch.testing.assert_close(
                actual.state_dict(), ref.state_dict(), rtol=0, atol=0
            )
            warm = run / "average.npz"
            train_scene.train(
                TinyCache(64), path / "longer", replace(plan, steps=1), warm=warm
            )
            incompatible = TinyCache(64)
            incompatible.config["layers"] = [2]
            with self.assertRaises(ValueError):
                train_scene.train(incompatible, path / "wrong", plan, warm=warm)


class TinyCache:
    """A stand-in for disk data. No pretrained model or network is needed."""

    def __init__(self, side=32):
        self.side = side
        self.config = {
            "format": 1,
            "models": "local",
            "layers": [1],
            "length": 3,
            "features": 8,
        }
        self.ids = {"train": torch.arange(8), "dev": torch.arange(8, 10)}
        with practice.seeded():
            self.codes = torch.randn(10, 128, side // 16, side // 16)
            self.tokens = torch.randn(10, 3, 8)
        self.empty = torch.zeros(1, 3, 8)

    def batch(self, ids):
        return self.codes[ids], self.tokens[ids]
