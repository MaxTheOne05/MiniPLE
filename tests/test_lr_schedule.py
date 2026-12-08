"""CPU checks for the configurable WSD cooldown (shape and floor) and its resume guard."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train

# Reference geometry from docs/BASELINE.md.
TOTAL, STAGE1, WARMUP = 18_310, 12_817, 62


def wsd_lr_v102(step, total_steps, stage1_steps, base_lr, warmup_steps):
    """Verbatim copy of train.wsd_lr at tag v1.0.2 (ab78ea3)."""
    warmup_steps = max(1, int(warmup_steps))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step < stage1_steps:
        return base_lr
    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * (1.0 - frac)


def lr(step, shape="linear", floor=0.0):
    return train.wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP, shape, floor)


class ScheduleTests(unittest.TestCase):
    def test_default_is_bitwise_identical_to_v102_at_every_step(self):
        for base in (1.0, 6e-4, 8e-4):
            for step in range(TOTAL):
                self.assertEqual(
                    train.wsd_lr(step, TOTAL, STAGE1, base, WARMUP),
                    wsd_lr_v102(step, TOTAL, STAGE1, base, WARMUP),
                    (base, step),
                )

    def test_warmup_and_stable_do_not_depend_on_cooldown_options(self):
        for step in range(STAGE1):
            ref = lr(step)
            for shape, floor in (("1-sqrt", 0.0), ("linear", 0.1), ("1-sqrt", 0.1)):
                self.assertEqual(lr(step, shape, floor), ref, (shape, floor, step))

    def test_cooldown_closed_forms_endpoints_and_monotonicity(self):
        n = TOTAL - STAGE1
        for shape, floor in (("linear", 0.0), ("1-sqrt", 0.0), ("linear", 0.1), ("1-sqrt", 0.1)):
            values = [lr(STAGE1 + i, shape, floor) for i in range(n)]
            self.assertEqual(values[0], 1.0, (shape, floor))
            self.assertAlmostEqual(values[-1], floor, places=12, msg=(shape, floor))
            for i, value in enumerate(values):
                frac = i / (n - 1)
                g = 1.0 - frac if shape == "linear" else 1.0 - math.sqrt(frac)
                self.assertAlmostEqual(value, floor + (1.0 - floor) * g, places=12)
            self.assertTrue(all(a >= b for a, b in zip(values, values[1:])), (shape, floor))

    def test_mean_cooldown_lr_matches_the_documented_averages(self):
        n = TOTAL - STAGE1
        mean = lambda shape, floor: sum(lr(STAGE1 + i, shape, floor) for i in range(n)) / n
        self.assertAlmostEqual(mean("linear", 0.0), 0.5, places=3)
        self.assertAlmostEqual(mean("1-sqrt", 0.0), 1 / 3, places=3)
        self.assertAlmostEqual(mean("linear", 0.1), 0.55, places=3)

    def test_invalid_options_are_rejected(self):
        with self.assertRaises(ValueError):
            lr(STAGE1, "unknown")
        for floor in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                lr(STAGE1, "linear", floor)


class DecayBranchGuardTests(unittest.TestCase):
    def schedule(self, shape="linear", floor=0.0):
        return {"decay_shape": shape, "decay_floor": floor}

    def test_same_cooldown_is_a_plain_resume_anywhere(self):
        for start in (1, STAGE1, STAGE1 + 1, TOTAL - 1):
            self.assertFalse(train.check_decay_branch(self.schedule(), self.schedule(), start, STAGE1))

    def test_v102_checkpoint_without_keys_counts_as_linear_to_zero(self):
        self.assertFalse(train.check_decay_branch({}, self.schedule(), STAGE1 + 100, STAGE1))
        self.assertTrue(train.check_decay_branch({}, self.schedule("1-sqrt"), STAGE1, STAGE1))

    def test_branching_at_cooldown_start_is_allowed(self):
        # stage1_end.pt stores step STAGE1 - 1, so the resumed run starts at STAGE1.
        self.assertTrue(train.check_decay_branch(self.schedule(), self.schedule("1-sqrt"), STAGE1, STAGE1))
        self.assertTrue(train.check_decay_branch(self.schedule(), self.schedule("linear", 0.1), STAGE1, STAGE1))

    def test_changing_cooldown_after_it_began_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cooldown mismatch"):
            train.check_decay_branch(self.schedule(), self.schedule("1-sqrt"), STAGE1 + 1, STAGE1)


class LauncherTests(unittest.TestCase):
    """scripts/train.sh forwards the new overrides and keeps reference defaults."""

    def run_launcher(self, extra_env):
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
                "open(os.environ['CALL_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n")
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n')
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for f in bindir.iterdir():
                f.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if k not in {"LR", "MUON_LR", "WEIGHT_DECAY", "DECAY_SHAPE", "DECAY_FLOOR", "SEED",
                                "OUT_DIR", "DATA_DIR", "PYTHON"}}
            env.update(PATH=str(bindir) + os.pathsep + env["PATH"], CALL_LOG=str(log),
                       PYTHON=str(bindir / "python"), **extra_env)
            subprocess.run(["bash", str(root / "scripts/train.sh")], env=env, check=True,
                           capture_output=True, text=True)
            return json.loads(log.read_text().splitlines()[-1])

    @staticmethod
    def flag(cmd, name):
        return cmd[cmd.index(name) + 1]

    def test_defaults_are_the_reference_recipe(self):
        cmd = self.run_launcher({})
        expected = {"--lr": "6e-4", "--muon-lr": "8e-4", "--weight-decay": "0.1",
                    "--decay-shape": "linear", "--decay-floor": "0.0", "--seed": "1337"}
        for name, value in expected.items():
            self.assertEqual(self.flag(cmd, name), value, name)
        parsed = {name: float(self.flag(cmd, name)) for name in ("--lr", "--muon-lr", "--weight-decay")}
        self.assertEqual(parsed, {"--lr": 6e-4, "--muon-lr": 8e-4, "--weight-decay": 0.1})

    def test_overrides_are_forwarded(self):
        cmd = self.run_launcher({"LR": "1.2e-3", "MUON_LR": "1.6e-3", "WEIGHT_DECAY": "0.05",
                                 "DECAY_SHAPE": "1-sqrt", "DECAY_FLOOR": "0.1",
                                 "SEED": "1338"})
        self.assertEqual([self.flag(cmd, n) for n in
                          ("--lr", "--muon-lr", "--weight-decay", "--decay-shape", "--decay-floor",
                           "--seed")],
                         ["1.2e-3", "1.6e-3", "0.05", "1-sqrt", "0.1", "1338"])


if __name__ == "__main__":
    unittest.main()
