"""Targeted unit tests for Track A PLE rebalance (A2-Width), P2 token freq, and guards."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from model import (  # noqa: E402
    C0_NUM_PARAMETERS,
    MiniPLE,
    MiniPLEConfig,
    TRACK_A_MAX_PARAMETERS,
    TRACK_A_MIN_PARAMETERS,
    check_track_a_parameter_band,
)
from muon import MuonAdamW  # noqa: E402
import analyze_token_freq  # noqa: E402
import check_cooldown_branch  # noqa: E402


class ParameterCountAndBandTests(unittest.TestCase):
    def test_c0_default_parameter_count(self):
        with torch.device("meta"):
            model = MiniPLE(MiniPLEConfig())
        self.assertEqual(model.num_parameters(), C0_NUM_PARAMETERS)
        self.assertEqual(model.num_parameters(), 146_496_016)
        check_track_a_parameter_band(model.num_parameters())

    def test_a2_width_parameter_count(self):
        with torch.device("meta"):
            model = MiniPLE(MiniPLEConfig(ple_dim=32, d_ff=4096))
        self.assertEqual(model.num_parameters(), 150_108_112)
        check_track_a_parameter_band(model.num_parameters())

    def test_out_of_band_rejected(self):
        with torch.device("meta"):
            too_small = MiniPLE(MiniPLEConfig(ple_dim=16, d_ff=3072)).num_parameters()
            too_large = MiniPLE(MiniPLEConfig(ple_dim=64, d_ff=4096)).num_parameters()
        self.assertLess(too_small, TRACK_A_MIN_PARAMETERS)
        self.assertGreater(too_large, TRACK_A_MAX_PARAMETERS)
        with self.assertRaisesRegex(ValueError, "outside the Track A"):
            check_track_a_parameter_band(too_small)
        with self.assertRaisesRegex(ValueError, "outside the Track A"):
            check_track_a_parameter_band(too_large)

    def test_train_py_rejects_out_of_band_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            data.mkdir()
            check_cooldown_branch.make_data(data)
            out = t / "out"
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "train.py"),
                "--data-dir",
                str(data),
                "--out-dir",
                str(out),
                "--stage1-tokens",
                "1024",
                "--decay-tokens",
                "512",
                "--mix-start-tokens",
                "512",
                "--warmup-tokens",
                "256",
                "--micro-batch",
                "2",
                "--grad-accum",
                "4",
                "--seq-len",
                "64",
                "--ple-dim",
                "16",
                "--d-ff",
                "3072",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--attn",
                "sdpa",
                "--loss-backend",
                "auto",
            ]
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("outside the Track A", res.stdout + res.stderr)


class LauncherEquivalenceTests(unittest.TestCase):
    def _run_launcher(self, extra_env: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/train.sh", root / "scripts/train.sh")
            ref = root / "baselines/validation"
            ref.mkdir(parents=True)
            (ref / "val_l2.bin").touch()
            (ref / "tokenizer.json").touch()
            data = root / "data/ultrafineweb_3b"
            data.mkdir(parents=True)
            (data / "metadata.json").write_text("{}")
            bindir = root / "bin"
            bindir.mkdir()
            log = root / "calls.jsonl"
            (bindir / "python").write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "open(os.environ['CALL_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            )
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n'
            )
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for f in bindir.iterdir():
                f.chmod(0o755)
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"PLE_DIM", "D_FF", "OUT_DIR", "DATA_DIR", "PYTHON"}
            }
            env.update(
                PATH=str(bindir) + os.pathsep + env["PATH"],
                CALL_LOG=str(log),
                PYTHON=str(bindir / "python"),
                **extra_env,
            )
            subprocess.run(
                ["bash", str(root / "scripts/train.sh")],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(log.read_text().splitlines()[-1])

    def test_default_train_sh_command_matches_c0(self):
        cmd = self._run_launcher({})
        self.assertNotIn("--ple-dim", cmd)
        self.assertNotIn("--d-ff", cmd)
        self.assertNotIn("--logical-pack-factor", cmd)
        self.assertNotIn("--fused-sink", cmd)
        self.assertEqual(cmd[cmd.index("--micro-batch") + 1], "20")
        self.assertEqual(cmd[cmd.index("--grad-accum") + 1], "4")

    def test_a2_width_env_forwarded(self):
        cmd = self._run_launcher({"PLE_DIM": "32", "D_FF": "4096"})
        self.assertEqual(cmd[cmd.index("--ple-dim") + 1], "32")
        self.assertEqual(cmd[cmd.index("--d-ff") + 1], "4096")


class A2WidthCheckpointResumeTests(unittest.TestCase):
    def test_a2_width_checkpoint_roundtrip_and_mismatch_guard(self):
        torch.manual_seed(42)
        cfg = MiniPLEConfig(
            vocab_size=32768,
            max_seq_len=64,
            ple_dim=32,
            d_ff=4096,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        m1 = MiniPLE(cfg).eval()
        self.assertEqual(m1.num_parameters(), 150_108_112)
        x = torch.randint(0, 32768, (2, 16))
        with torch.no_grad():
            logits1 = m1(x, return_logits=True)["logits"]

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ckpt_path = t / "a2w.pt"
            from dataclasses import asdict

            torch.save({"model_config": asdict(cfg), "model": m1.state_dict()}, ckpt_path)
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg2 = MiniPLEConfig.from_checkpoint(loaded["model_config"])
            self.assertEqual(cfg2.ple_dim, 32)
            self.assertEqual(cfg2.d_ff, 4096)
            m2 = MiniPLE(cfg2).eval()
            m2.load_state_dict(loaded["model"])
            with torch.no_grad():
                logits2 = m2(x, return_logits=True)["logits"]
            self.assertTrue(torch.equal(logits1, logits2))


class TokenFreqAnalysisTests(unittest.TestCase):
    def test_analyze_token_freq_synthetic_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vocab_size = 100
            (d / "metadata.json").write_text(json.dumps({"vocab_size": vocab_size}))
            # Token 0 appears 600 times, token 1 appears 60 times, token 2 appears 12 times,
            # token 3 appears 4 times, tokens 4..99 appear 0 times.
            s0 = np.array([0] * 600 + [1] * 50, dtype=np.uint16)
            s1 = np.array([1] * 10 + [2] * 12 + [3] * 4, dtype=np.uint16)
            val = np.array([99] * 100, dtype=np.uint16)  # should be excluded by default
            s0.tofile(d / "train_000.bin")
            s1.tofile(d / "train_001.bin")
            val.tofile(d / "val_l2.bin")
            val_sha = hashlib.sha256((d / "val_l2.bin").read_bytes()).hexdigest()

            out_json = d / "out" / "freq.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/analyze_token_freq.py"),
                    "--data-dir",
                    str(d),
                    "--chunk-tokens",
                    "100",
                    "--out",
                    str(out_json),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("total_tokens=676", res.stdout)
            stats = json.loads(out_json.read_text())
            self.assertEqual(stats["vocab_size"], vocab_size)
            self.assertEqual(stats["total_tokens"], 676)
            self.assertEqual(stats["per_file_tokens"], {"train_000.bin": 650, "train_001.bin": 26})
            # Unseen (< 1): 96 rows (4..99)
            self.assertEqual(stats["rarity_below_n"]["1"]["vocab_rows_below"], 96)
            # < 5: 96 + token 3 (4) = 97
            self.assertEqual(stats["rarity_below_n"]["5"]["vocab_rows_below"], 97)
            # < 10: 97
            self.assertEqual(stats["rarity_below_n"]["10"]["vocab_rows_below"], 97)
            # < 50: 97 + token 2 (12) = 98
            self.assertEqual(stats["rarity_below_n"]["50"]["vocab_rows_below"], 98)
            # < 100: 98 + token 1 (60) = 99
            self.assertEqual(stats["rarity_below_n"]["100"]["vocab_rows_below"], 99)
            # < 500: 99
            self.assertEqual(stats["rarity_below_n"]["500"]["vocab_rows_below"], 99)
            # < 1000: 100 (all)
            self.assertEqual(stats["rarity_below_n"]["1000"]["vocab_rows_below"], 100)
            self.assertGreater(stats["gini"], 0.9)
            self.assertLessEqual(stats["gini"], 1.0)
            self.assertEqual(val_sha, hashlib.sha256((d / "val_l2.bin").read_bytes()).hexdigest())


class Tier3FrontierConfigTests(unittest.TestCase):
    def test_a2x16max_parameter_count_band_and_mlp_shapes(self):
        cfg = MiniPLEConfig(
            vocab_size=32768,
            max_seq_len=64,
            ple_dim=16,
            d_ff=4992,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        with torch.device("meta"):
            model = MiniPLE(cfg)
        n_params = model.num_parameters()
        self.assertEqual(n_params, 160_761_520)
        self.assertLessEqual(n_params, TRACK_A_MAX_PARAMETERS)
        check_track_a_parameter_band(n_params)

        state = dict(model.named_parameters())
        self.assertEqual(tuple(state["blocks.0.mlp.fc1.weight"].shape), (4992, 640))
        self.assertEqual(tuple(state["blocks.0.mlp.fc2.weight"].shape), (640, 4992))

        opt = MuonAdamW(
            model,
            lr=1.8e-3,
            muon_lr=2.4e-3,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            compile_ns=False,
        )
        muon_group, adamw_group = opt.param_groups
        muon_params = sum(p.numel() for p in muon_group["params"])
        adamw_params = sum(p.numel() for p in adamw_group["params"])
        self.assertEqual(muon_params, 130_314_240)
        self.assertEqual(adamw_params, 30_447_280)
        self.assertEqual(muon_params + adamw_params, 160_761_520)

    def test_decoupled_lr_param_groups_separated(self):
        cfg = MiniPLEConfig(
            vocab_size=32768,
            max_seq_len=64,
            ple_dim=32,
            d_ff=4096,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        with torch.device("meta"):
            model = MiniPLE(cfg)
        opt = MuonAdamW(
            model,
            lr=1.2e-3,
            muon_lr=3.2e-3,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            compile_ns=False,
        )
        muon_group, adamw_group = opt.param_groups
        self.assertEqual(muon_group["kind"], "muon")
        self.assertEqual(muon_group["lr"], 3.2e-3)
        self.assertEqual(muon_group["initial_lr"], 3.2e-3)
        self.assertEqual(muon_group["weight_decay"], 0.1)
        self.assertEqual(adamw_group["kind"], "adamw")
        self.assertEqual(adamw_group["lr"], 1.2e-3)
        self.assertEqual(adamw_group["initial_lr"], 1.2e-3)
        self.assertEqual(adamw_group["weight_decay"], 0.0)
        self.assertIn("blocks.0.mlp.fc1.weight", muon_group["param_names"])
        self.assertIn("ple_embedding.weight", adamw_group["param_names"])


if __name__ == "__main__":
    unittest.main()
