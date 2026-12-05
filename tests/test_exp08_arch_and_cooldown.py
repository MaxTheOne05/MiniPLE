"""Deterministic unit tests for EXP08 (A2M32-v2, cooldown curves, decoupled LR, CPU EMA)."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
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
import train  # noqa: E402


class Exp08ArchTests(unittest.TestCase):
    def _v2_cfg(self, **overrides) -> MiniPLEConfig:
        base = dict(
            vocab_size=128,
            max_seq_len=32,
            n_layers=8,
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            local_window=4,
            attention_pattern=default_attention_pattern(8),
            ple_dim=8,
            attn_backend="sdpa",
            loss_backend="chunked",
            value_residual=True,
            value_residual_per_head=True,
            x0_residual=True,
            unet_skip=True,
            branch_scale=True,
        )
        base.update(overrides)
        return MiniPLEConfig(**base)

    def test_a2m32_v2_exact_param_counts_and_validation(self):
        cfg = MiniPLEConfig(
            n_layers=18, d_model=768, n_heads=12, n_kv_heads=3,
            d_ff=3200, ple_dim=32,
            value_residual=True, value_residual_per_head=True,
            x0_residual=True, unet_skip=True, branch_scale=True,
            attn_backend="sdpa", loss_backend="chunked",
        )
        with torch.device("meta"):
            model = MiniPLE(cfg)
        self.assertEqual(model.num_parameters(), 160_429_226)
        check_track_a_parameter_band(160_429_226)
        opt = MuonAdamW(
            model, lr=2.1e-3, muon_lr=2.8e-3, weight_decay=0.1,
            betas=(0.9, 0.95), compile_ns=False,
        )
        self.assertEqual(sum(p.numel() for p in opt.param_groups[0]["params"]), 116_342_784)
        self.assertEqual(sum(p.numel() for p in opt.param_groups[1]["params"]), 44_086_442)

        with self.assertRaisesRegex(ValueError, "value_residual=True"):
            MiniPLEConfig(value_residual=False, value_residual_per_head=True).validate()

    def test_strict_causality_all_a2m32_v2_flags(self):
        torch.manual_seed(42)
        model = MiniPLE(self._v2_cfg()).eval()
        x1 = torch.randint(0, 128, (2, 12))
        x2 = x1.clone()
        x2[:, 7:] = (x2[:, 7:] + 19) % 128
        with torch.no_grad():
            l1 = model(x1, return_logits=True)["logits"]
            l2 = model(x2, return_logits=True)["logits"]
        self.assertEqual((l1[:, :7] - l2[:, :7]).abs().max().item(), 0.0)

    def test_kv_cache_equivalence_all_a2m32_v2_flags(self):
        import attention_sinks
        import model as model_mod

        torch.manual_seed(17)
        cfg = self._v2_cfg()
        model = MiniPLE(cfg).eval()
        # Set non-zero u_lambda so U-Net skip path is actively exercised in cache equivalence.
        with torch.no_grad():
            for blk in model.blocks:
                if blk.u_lambda is not None:
                    blk.u_lambda.fill_(0.25)
                if blk.attn.v_res_logit is not None:
                    blk.attn.v_res_logit.copy_(torch.tensor([-0.4, 0.7]))
        tokens = torch.randint(0, 128, (2, 10))
        with torch.no_grad():
            full_logits = model(tokens, return_logits=True)["logits"]

        def cpu_cached_attn(q, k, v, k_cache, v_cache, cache_lengths, sink_logits,
                            window_left=-1, rotary_cos=None, rotary_sin=None):
            start = int(cache_lengths[0].item())
            t = q.shape[1]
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
            pos_q = torch.arange(start, start + t)[:, None]
            pos_k = torch.arange(total)[None, :]
            mask = pos_k <= pos_q
            if window_left >= 0:
                mask = mask & ((pos_q - pos_k) <= window_left)
            return attention_sinks.sdpa_attention_with_sink(
                q.transpose(1, 2), k_all, v_all, sink_logits, mask=mask, dropout_p=0.0,
            ).transpose(1, 2).contiguous()

        orig = model_mod.cached_attention_with_sink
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

    def test_gradient_checkpointing_and_muon_routing(self):
        torch.manual_seed(23)
        cfg = self._v2_cfg(gradient_checkpointing=True)
        model = MiniPLE(cfg).train()
        with torch.no_grad():
            for blk in model.blocks:
                torch.nn.init.normal_(blk.attn.out_proj.weight, std=0.02)
                torch.nn.init.normal_(blk.mlp.fc2.weight, std=0.02)
        opt = MuonAdamW(
            model, lr=2.1e-3, muon_lr=2.8e-3, weight_decay=0.1,
            betas=(0.9, 0.95), compile_ns=False,
        )
        muon_names = set(opt.param_groups[0]["param_names"])
        adamw_names = set(opt.param_groups[1]["param_names"])
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        x = torch.randint(0, 128, (2, 8))
        y = torch.randint(0, 128, (2, 8))
        loss = model(x, targets=y)
        loss.backward()

        for idx, blk in enumerate(model.blocks):
            for p_name, param in (
                (f"blocks.{idx}.attn_lambda", blk.attn_lambda),
                (f"blocks.{idx}.mlp_lambda", blk.mlp_lambda),
                (f"blocks.{idx}.ple_lambda", blk.ple_lambda),
            ):
                self.assertIn(p_name, adamw_names)
                self.assertNotIn(p_name, muon_names)
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().max().item(), 0.0)
            if idx > 0:
                self.assertEqual(tuple(blk.attn.v_res_logit.shape), (2,))
                self.assertIn(f"blocks.{idx}.attn.v_res_logit", adamw_names)
                self.assertIsNotNone(blk.attn.v_res_logit.grad)
                self.assertTrue(torch.isfinite(blk.attn.v_res_logit.grad).all())
                self.assertGreater(blk.attn.v_res_logit.grad.abs().max().item(), 0.0)
            if idx >= cfg.unet_skip_start:
                self.assertIn(f"blocks.{idx}.u_lambda", adamw_names)
                self.assertIsNotNone(blk.u_lambda.grad)
                self.assertTrue(torch.isfinite(blk.u_lambda.grad).all())
                self.assertGreater(blk.u_lambda.grad.abs().max().item(), 0.0)

    def test_legacy_from_checkpoint_and_resume_mismatch_guards(self):
        legacy = {
            "architecture_version": 2, "vocab_size": 32768, "max_seq_len": 2048,
            "n_layers": 18, "d_model": 640, "d_ff": 3072, "n_heads": 8, "n_kv_heads": 2,
            "head_dim": 64, "local_window": 256, "attention_pattern": "GGLLLGLLLGLLLGLLLG",
            "global_nope": True, "ple_dim": 64,
        }
        cfg = MiniPLEConfig.from_checkpoint(legacy)
        self.assertFalse(cfg.value_residual_per_head)
        self.assertFalse(cfg.unet_skip)
        self.assertFalse(cfg.branch_scale)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            data.mkdir()
            check_cooldown_branch.make_data(data)
            meta = json.loads((data / "metadata.json").read_text())
            ckpt_path = t / "ckpt.pt"
            ckpt_cfg = MiniPLEConfig(
                vocab_size=int(meta["vocab_size"]), max_seq_len=64,
                d_model=768, n_heads=12, n_kv_heads=3, d_ff=3200, ple_dim=32,
                value_residual=True, value_residual_per_head=True,
                x0_residual=True, unet_skip=True, branch_scale=True,
            )
            torch.save({"model_config": asdict(ckpt_cfg), "optimizer": {"muon_version": 1}}, ckpt_path)
            res = subprocess.run(
                [
                    sys.executable, "-u", str(ROOT / "train.py"),
                    "--data-dir", str(data), "--out-dir", str(t / "out"),
                    "--resume", str(ckpt_path),
                    "--stage1-tokens", "1024", "--decay-tokens", "512",
                    "--mix-start-tokens", "512", "--warmup-tokens", "256",
                    "--micro-batch", "2", "--grad-accum", "4", "--seq-len", "64",
                    "--d-model", "768", "--n-heads", "12", "--n-kv-heads", "3",
                    "--d-ff", "3200", "--ple-dim", "32",
                    "--value-residual", "--x0-residual",
                    "--device", "cpu", "--dtype", "fp32", "--attn", "sdpa", "--loss-backend", "auto",
                ],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Resume architecture mismatch", res.stdout + res.stderr)


class Exp08CooldownAndEmaTests(unittest.TestCase):
    def test_new_cooldown_curves_and_decoupled_decay_start(self):
        total, stage1, warmup = 1000, 700, 50
        for floor in (0.0, 0.1):
            lin_vals = [train.wsd_lr(stage1 + i, total, stage1, 1.0, warmup, "linear", floor)
                        for i in range(total - stage1)]
            lin_tail = lin_vals[-2] - lin_vals[-1]
            for shape in ("cosine", "pow-1.5", "pow-2"):
                vals = [train.wsd_lr(stage1 + i, total, stage1, 1.0, warmup, shape, floor)
                        for i in range(total - stage1)]
                self.assertEqual(vals[0], 1.0)
                self.assertAlmostEqual(vals[-1], floor, places=12)
                self.assertTrue(all(a >= b for a, b in zip(vals, vals[1:])))
                # Smooth landing (final-step slope strictly smaller than linear)
                self.assertLess(vals[-2] - vals[-1], lin_tail * 0.25)
        # Decoupled LR decay start at 600 vs 700
        self.assertEqual(train.wsd_lr(650, total, 700, 1.0, warmup, "linear", 0.0), 1.0)
        self.assertLess(train.wsd_lr(650, total, 600, 1.0, warmup, "linear", 0.0), 1.0)

    def test_linear_tail_sqrt_cooldown(self):
        base_lr = 2.4e-3
        # Exact 3B schedule: total_steps=18310, lr_decay_start_step=10986 -> decay_steps=7324
        total, stage1, warmup = 18310, 10986, 61
        decay_steps = total - stage1
        # Exact continuity at frac = 0.75 (synthetic grid with (decay_steps - 1) divisible by 4)
        self.assertEqual(
            train.wsd_lr(700 + 75, 801, 700, base_lr, 50, "linear-tail-sqrt", 0.0),
            0.25 * base_lr,
        )
        # Bit-for-bit match with linear for frac <= 0.75, strictly below for 0.75 < frac < 1.0, 0.0 at frac = 1.0
        for step in range(stage1, total):
            frac = min(1.0, (step - stage1) / (decay_steps - 1))
            lr_lin = train.wsd_lr(step, total, stage1, base_lr, warmup, "linear", 0.0)
            lr_tail = train.wsd_lr(step, total, stage1, base_lr, warmup, "linear-tail-sqrt", 0.0)
            if frac <= 0.75:
                self.assertEqual(lr_tail, lr_lin, f"step={step} frac={frac}")
            elif frac < 1.0:
                self.assertLess(lr_tail, lr_lin, f"step={step} frac={frac}")
            else:
                self.assertEqual(lr_tail, 0.0)
        # Explicit check on step 12,817 (inside frac <= 0.75) and final step 18,309
        self.assertEqual(
            train.wsd_lr(12817, total, stage1, base_lr, warmup, "linear-tail-sqrt", 0.0),
            train.wsd_lr(12817, total, stage1, base_lr, warmup, "linear", 0.0),
        )
        self.assertEqual(
            train.wsd_lr(total - 1, total, stage1, base_lr, warmup, "linear-tail-sqrt", 0.0),
            0.0,
        )

    def test_check_decay_branch_linear_tail_sqrt(self):
        ckpt_sched = {"decay_shape": "linear", "decay_floor": 0.0}
        tail_sched = {"decay_shape": "linear-tail-sqrt", "decay_floor": 0.0, "total_steps": 18310}
        sqrt_sched = {"decay_shape": "1-sqrt", "decay_floor": 0.0, "total_steps": 18310}
        # Branching at step 12,817 (frac=0.2500 <= 0.75) from linear -> linear-tail-sqrt is allowed
        self.assertTrue(train.check_decay_branch(ckpt_sched, tail_sched, 12817, 10986))
        # Other post-decay-start changes remain rejected
        with self.assertRaises(ValueError):
            train.check_decay_branch(ckpt_sched, sqrt_sched, 12817, 10986)
        # Branching past frac > 0.75 (step 16,500) is rejected
        with self.assertRaises(ValueError):
            train.check_decay_branch(ckpt_sched, tail_sched, 16500, 10986)

    def test_cpu_fp32_ema_update_helper(self):
        w = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        shadow = {"w": w.detach().to(device="cpu", dtype=torch.float32).clone()}
        src = {"w": torch.tensor([3.0, 4.0], dtype=torch.bfloat16)}
        train.update_cpu_ema(shadow, src, decay=0.9)
        self.assertEqual(shadow["w"].dtype, torch.float32)
        self.assertEqual(shadow["w"].device.type, "cpu")
        self.assertTrue(torch.allclose(shadow["w"], torch.tensor([1.2, 2.2]), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
