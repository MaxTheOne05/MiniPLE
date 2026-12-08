"""Deterministic unit tests for next-gen Track A MiniPLE extensions."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from model import (  # noqa: E402
    MiniPLE,
    MiniPLEConfig,
    check_track_a_parameter_band,
    default_attention_pattern,
)
from muon import MuonAdamW  # noqa: E402
import check_cooldown_branch  # noqa: E402


class NextGenParamCountsTests(unittest.TestCase):
    def test_default_attention_pattern(self):
        self.assertEqual(default_attention_pattern(18), "GGLLLGLLLGLLLGLLLG")
        pat23 = default_attention_pattern(23)
        self.assertEqual(len(pat23), 23)
        self.assertTrue(pat23.startswith("GG"))
        self.assertTrue(pat23.endswith("G"))
        self.assertEqual(set(pat23), {"G", "L"})

    def test_nextgen_configs_param_counts_and_band(self):
        cases = [
            (
                "A2M-32+VRX0",
                dict(
                    n_layers=18, d_model=768, n_heads=12, n_kv_heads=3,
                    d_ff=3200, ple_dim=32, value_residual=True, x0_residual=True,
                ),
                160_429_133, 116_342_784, 44_086_349,
            ),
            (
                "A2M-16+VRX0",
                dict(
                    n_layers=18, d_model=768, n_heads=12, n_kv_heads=3,
                    d_ff=3584, ple_dim=16, value_residual=True, x0_residual=True,
                ),
                160_944_941, 126_296_064, 34_648_877,
            ),
            (
                "A2D-32+VRX0",
                dict(
                    n_layers=23, d_model=640, n_heads=10, n_kv_heads=2,
                    d_ff=3072, ple_dim=32,
                    attention_pattern=default_attention_pattern(23),
                    value_residual=True, x0_residual=True,
                ),
                159_600_906, 114_462_720, 45_138_186,
            ),
        ]
        for label, kwargs, exp_tot, exp_muon, exp_adamw in cases:
            with self.subTest(label=label):
                cfg = MiniPLEConfig(**kwargs, attn_backend="sdpa", loss_backend="chunked")
                with torch.device("meta"):
                    model = MiniPLE(cfg)
                self.assertEqual(model.num_parameters(), exp_tot)
                check_track_a_parameter_band(exp_tot)
                opt = MuonAdamW(
                    model, lr=2.4e-3, muon_lr=3.2e-3, weight_decay=0.1,
                    betas=(0.9, 0.95), compile_ns=False,
                )
                muon_group, adamw_group = opt.param_groups
                self.assertEqual(sum(p.numel() for p in muon_group["params"]), exp_muon)
                self.assertEqual(sum(p.numel() for p in adamw_group["params"]), exp_adamw)


class NextGenBehaviorTests(unittest.TestCase):
    def _small_cfg(self, **overrides) -> MiniPLEConfig:
        base = dict(
            vocab_size=128,
            max_seq_len=32,
            n_layers=4,
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            local_window=4,
            attention_pattern=default_attention_pattern(4),
            ple_dim=8,
            attn_backend="sdpa",
            loss_backend="chunked",
            value_residual=True,
            x0_residual=True,
        )
        base.update(overrides)
        return MiniPLEConfig(**base)

    def test_strict_causality_with_vr_and_x0(self):
        torch.manual_seed(7)
        model = MiniPLE(self._small_cfg()).eval()
        x1 = torch.randint(0, 128, (2, 12))
        x2 = x1.clone()
        x2[:, 7:] = (x2[:, 7:] + 13) % 128
        with torch.no_grad():
            l1 = model(x1, return_logits=True)["logits"]
            l2 = model(x2, return_logits=True)["logits"]
        diff_prefix = (l1[:, :7] - l2[:, :7]).abs().max().item()
        self.assertEqual(diff_prefix, 0.0)

    def test_kv_cache_equivalence_with_vr_and_x0(self):
        import attention_sinks

        torch.manual_seed(11)
        cfg = self._small_cfg()
        model = MiniPLE(cfg).eval()
        tokens = torch.randint(0, 128, (2, 10))
        with torch.no_grad():
            full_logits = model(tokens, return_logits=True)["logits"]

        def cpu_cached_attn(q, k, v, k_cache, v_cache, cache_lengths, sink_logits,
                            window_left=-1, rotary_cos=None, rotary_sin=None):
            b, t, _, _ = q.shape
            start = int(cache_lengths[0].item())
            if rotary_cos is not None and rotary_sin is not None:
                cos = rotary_cos[start:start + t].to(q.dtype)[None, :, None, :]
                sin = rotary_sin[start:start + t].to(q.dtype)[None, :, None, :]
                for tensor in (q, k):
                    even, odd = tensor[..., 0::2], tensor[..., 1::2]
                    out_e = even * cos - odd * sin
                    out_o = even * sin + odd * cos
                    tensor[..., 0::2] = out_e
                    tensor[..., 1::2] = out_o
            k_cache[:, start:start + t] = k
            v_cache[:, start:start + t] = v
            total = start + t
            k_all = k_cache[:, :total].transpose(1, 2).repeat_interleave(2, dim=1)
            v_all = v_cache[:, :total].transpose(1, 2).repeat_interleave(2, dim=1)
            q_sdpa = q.transpose(1, 2)
            pos_q = torch.arange(start, start + t)[:, None]
            pos_k = torch.arange(total)[None, :]
            mask = pos_k <= pos_q
            if window_left >= 0:
                mask = mask & ((pos_q - pos_k) <= window_left)
            return attention_sinks.sdpa_attention_with_sink(
                q_sdpa, k_all, v_all, sink_logits, mask=mask, dropout_p=0.0,
            ).transpose(1, 2).contiguous()

        orig = attention_sinks.cached_attention_with_sink
        import model as model_mod
        model_mod.cached_attention_with_sink = cpu_cached_attn
        try:
            shape = (2, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
            cache = [(torch.zeros(shape), torch.zeros(shape)) for _ in model.blocks]
            lengths = torch.zeros(2, dtype=torch.int32)
            with torch.no_grad():
                prefill_logits = model.forward_cached(tokens[:, :6], cache, lengths)
                self.assertLess((prefill_logits - full_logits[:, 5]).abs().max().item(), 1e-4)
                for step in range(6, 10):
                    step_logits = model.forward_cached(tokens[:, step:step + 1], cache, lengths)
                    self.assertLess((step_logits - full_logits[:, step]).abs().max().item(), 1e-4)
        finally:
            model_mod.cached_attention_with_sink = orig

    def test_gradient_checkpointing_backward_all_new_params_get_grads(self):
        torch.manual_seed(19)
        cfg = self._small_cfg(gradient_checkpointing=True)
        model = MiniPLE(cfg).train()
        x = torch.randint(0, 128, (2, 8))
        y = torch.randint(0, 128, (2, 8))
        loss = model(x, targets=y)
        loss.backward()
        for idx, block in enumerate(model.blocks):
            self.assertIsNotNone(block.resid_lambda.grad)
            self.assertIsNotNone(block.x0_lambda.grad)
            self.assertTrue(torch.isfinite(block.resid_lambda.grad).all())
            self.assertTrue(torch.isfinite(block.x0_lambda.grad).all())
            if idx > 0:
                self.assertIsNotNone(block.attn.v_res_logit.grad)
                self.assertTrue(torch.isfinite(block.attn.v_res_logit.grad).all())

    def test_muon_adamw_routing_puts_new_1d_params_in_adamw(self):
        model = MiniPLE(self._small_cfg())
        opt = MuonAdamW(
            model, lr=2.4e-3, muon_lr=3.2e-3, weight_decay=0.1,
            betas=(0.9, 0.95), compile_ns=False,
        )
        muon_names = set(opt.param_groups[0]["param_names"])
        adamw_names = set(opt.param_groups[1]["param_names"])
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        for idx in range(4):
            self.assertIn(f"blocks.{idx}.resid_lambda", adamw_names)
            self.assertIn(f"blocks.{idx}.x0_lambda", adamw_names)
            self.assertNotIn(f"blocks.{idx}.resid_lambda", muon_names)
            if idx > 0:
                self.assertIn(f"blocks.{idx}.attn.v_res_logit", adamw_names)
                self.assertNotIn(f"blocks.{idx}.attn.v_res_logit", muon_names)

    def test_legacy_from_checkpoint_and_resume_mismatch_guards(self):
        legacy_dict = {
            "architecture_version": 2,
            "vocab_size": 32768,
            "max_seq_len": 2048,
            "n_layers": 18,
            "d_model": 640,
            "d_ff": 3072,
            "n_heads": 8,
            "n_kv_heads": 2,
            "head_dim": 64,
            "local_window": 256,
            "attention_pattern": "GGLLLGLLLGLLLGLLLG",
            "global_nope": True,
            "ple_dim": 64,
        }
        cfg = MiniPLEConfig.from_checkpoint(legacy_dict)
        self.assertFalse(cfg.value_residual)
        self.assertFalse(cfg.x0_residual)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            data.mkdir()
            check_cooldown_branch.make_data(data)
            meta = json.loads((data / "metadata.json").read_text())
            ckpt_path = t / "ckpt.pt"
            ckpt_cfg = MiniPLEConfig(
                vocab_size=int(meta["vocab_size"]),
                max_seq_len=64,
                d_model=768,
                n_heads=12,
                n_kv_heads=3,
                d_ff=3200,
                ple_dim=32,
                value_residual=True,
                x0_residual=True,
            )
            torch.save(
                {"model_config": asdict(ckpt_cfg), "optimizer": {"muon_version": 1}},
                ckpt_path,
            )
            for extra_flags in (
                ["--d-model", "640", "--n-heads", "12", "--n-kv-heads", "3",
                 "--d-ff", "3200", "--ple-dim", "32", "--value-residual", "--x0-residual"],
                ["--d-model", "768", "--n-heads", "12", "--n-kv-heads", "3",
                 "--d-ff", "3200", "--ple-dim", "32"],
            ):
                res = subprocess.run(
                    [
                        sys.executable, "-u", str(ROOT / "train.py"),
                        "--data-dir", str(data), "--out-dir", str(t / "out"),
                        "--resume", str(ckpt_path),
                        "--stage1-tokens", "1024", "--decay-tokens", "512",
                        "--mix-start-tokens", "512", "--warmup-tokens", "256",
                        "--micro-batch", "2", "--grad-accum", "4", "--seq-len", "64",
                        "--device", "cpu", "--dtype", "fp32", "--attn", "sdpa",
                        "--loss-backend", "auto", *extra_flags,
                    ],
                    cwd=ROOT, capture_output=True, text=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("Resume architecture mismatch", res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
