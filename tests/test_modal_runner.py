"""Offline checks of scripts/modal_miniple.py: no Modal account, no GPU, no cost.

The Modal volume is a temporary directory, `nvidia-smi` and `flock` are stubs, and the
final `train.py` training call is recorded instead of executed. Everything else runs for
real: tag guard, run-directory guard, checkpoint SHA256 check, clean checkout of the
tagged commit, `scripts/train.sh` and its CPU data validation. Skipped if `modal` is not
installed (it is not a training dependency).
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import modal  # noqa: F401
    HAVE_MODAL = True
except ImportError:
    HAVE_MODAL = False

TAG = "run/TEST-offline"


@unittest.skipUnless(HAVE_MODAL, "modal not installed")
class ModalRunnerOfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("modal_miniple", ROOT / "scripts/modal_miniple.py")
        cls.mm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mm)
        import check_cooldown_branch
        cls.make_data = staticmethod(check_cooldown_branch.make_data)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        # Source "mount": a clone of the committed repo plus a test tag on its HEAD.
        self.src = t / "src"
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(self.src)], check=True)
        subprocess.run(["git", "-C", str(self.src), "tag", TAG], check=True)
        self.head = subprocess.check_output(["git", "-C", str(self.src), "rev-parse", "HEAD"], text=True).strip()
        # Volume layout.
        self.ws = t / "workspace"
        data = self.ws / "data" / "ultrafineweb_3b"
        data.mkdir(parents=True)
        self.make_data(data)
        (self.ws / "hashes").mkdir()
        for name in ("data_hashes.txt", "prep_env.txt", "prepare.log"):
            (self.ws / "hashes" / name).write_text("fixture\n")
        trunk = self.ws / "runs" / "CD-C0-s1337"
        trunk.mkdir(parents=True)
        self.ckpt = trunk / "stage1_end.pt"
        self.ckpt.write_bytes(b"fake stage1_end checkpoint")
        self.ckpt_sha = hashlib.sha256(self.ckpt.read_bytes()).hexdigest()
        # Stub binaries; `python3` records the training call and delegates everything else.
        self.bin = t / "bin"
        self.bin.mkdir()
        self.calls = t / "train_calls.jsonl"
        (self.bin / "nvidia-smi").write_text(
            '#!/bin/bash\n'
            '# --query-compute-apps must print nothing (GPU idle), or train.sh waits forever.\n'
            'if [[ "$*" == *query-gpu=uuid* ]]; then echo GPU-OFFLINE-TEST; '
            'elif [[ " $* " == *" -q "* ]]; then echo "Product Name : OFFLINE STUB"; fi\n')
        (self.bin / "flock").write_text("#!/bin/bash\nexit 0\n")
        (self.bin / "python3").write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "args = sys.argv[1:]\n"
            "if 'train.py' in args and '--validate-data-only' not in args:\n"
            f"    open({str(self.calls)!r}, 'a').write(json.dumps(args) + '\\n')\n"
            "    sys.exit(0)\n"
            f"os.execv({sys.executable!r}, [{sys.executable!r}, *args])\n")
        for f in self.bin.iterdir():
            f.chmod(0o755)
        mm = self.mm
        for name, value in (("SRC_MOUNT", self.src), ("REPO_DIR", t / "repo"),
                            ("WORKSPACE", self.ws), ("DATA_DIR", data), ("vol", mock.Mock())):
            patcher = mock.patch.object(mm, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # _run_shell binds cwd=REPO_DIR as a default at import time; follow the patched value.
        original_run_shell = mm._run_shell
        run_shell = mock.patch.object(
            mm, "_run_shell",
            side_effect=lambda cmd, cwd=None, env=None: original_run_shell(cmd, cwd=cwd or mm.REPO_DIR, env=env))
        run_shell.start()
        self.addCleanup(run_shell.stop)
        env = mock.patch.dict(os.environ, {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"})
        env.start()
        self.addCleanup(env.stop)

    def train(self, run_id, **kw):
        self.mm._execute_training(run_id=run_id, git_ref=kw.pop("git_ref", TAG),
                                  resume_checkpoint=str(self.ckpt), resume_sha256=self.ckpt_sha, **kw)

    def recorded(self):
        return [json.loads(l) for l in self.calls.read_text().splitlines()] if self.calls.exists() else []

    @staticmethod
    def flag(cmd, name):
        return cmd[cmd.index(name) + 1]

    def test_branches_reach_train_py_with_the_right_schedule(self):
        arms = {"CD-C1-s1337": ("linear", "0.0"), "CD-T1-s1337": ("1-sqrt", "0.0"),
                "CD-T2-s1337": ("linear", "0.1")}
        for run_id, (shape, floor) in arms.items():
            self.train(run_id, decay_shape=shape, decay_floor=floor)
        calls = self.recorded()
        self.assertEqual(len(calls), 3)
        for cmd, (run_id, (shape, floor)) in zip(calls, arms.items()):
            self.assertEqual(self.flag(cmd, "--decay-shape"), shape)
            self.assertEqual(self.flag(cmd, "--decay-floor"), floor)
            self.assertEqual(self.flag(cmd, "--resume"), str(self.ckpt))
            self.assertEqual(self.flag(cmd, "--out-dir"), str(self.ws / "runs" / run_id))
            for name, value in (("--lr", "6e-4"), ("--muon-lr", "8e-4"), ("--weight-decay", "0.1"),
                                ("--seed", "1337"), ("--micro-batch", "20"), ("--grad-accum", "4")):
                self.assertEqual(self.flag(cmd, name), value, (run_id, name))
            launch = json.loads((self.ws / "artifacts" / run_id / "launch_env.json").read_text())
            self.assertEqual(launch["commit_sha"], self.head)
            self.assertEqual(launch["resume_sha256"], self.ckpt_sha)
            self.assertEqual(launch["env"]["DECAY_SHAPE"], shape)
            status = (self.ws / "runs" / run_id / "status").read_text().strip()
            self.assertEqual(status, "complete")
            log = (self.ws / "runs" / run_id / "prepare.log").read_text()
            self.assertIn("Prepared data and frozen validation/tokenizer verified", log)

    def test_branch_name_is_rejected_before_any_work(self):
        with self.assertRaisesRegex(RuntimeError, "not a tag"):
            self.train("CD-T1-s1337", git_ref="main", decay_shape="1-sqrt")
        self.assertFalse((self.ws / "runs" / "CD-T1-s1337").exists())
        self.assertEqual(self.recorded(), [])

    def test_reusing_a_run_directory_is_rejected(self):
        self.train("CD-T1-s1337", decay_shape="1-sqrt")
        with self.assertRaisesRegex(RuntimeError, "already contains files"):
            self.train("CD-T1-s1337", decay_shape="1-sqrt")
        self.assertEqual(len(self.recorded()), 1)

    def test_resume_requires_and_checks_the_checkpoint_hash(self):
        with self.assertRaisesRegex(RuntimeError, "required"):
            self.mm._execute_training(run_id="CD-T1-s1337", git_ref=TAG,
                                      resume_checkpoint=str(self.ckpt), decay_shape="1-sqrt")
        with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
            self.mm._execute_training(run_id="CD-T1-s1337", git_ref=TAG, resume_checkpoint=str(self.ckpt),
                                      resume_sha256="0" * 64, decay_shape="1-sqrt")
        self.assertEqual(self.recorded(), [])
        self.assertFalse((self.ws / "runs" / "CD-T1-s1337").exists())

    def test_harvest_rejects_a_branch_name(self):
        out = self.ws / "runs" / "CD-T1-s1337"
        out.mkdir(parents=True)
        (out / "final_l3_mix.pt").write_bytes(b"x")
        with self.assertRaisesRegex(RuntimeError, "not a tag"):
            self.mm._execute_harvest(run_id="CD-T1-s1337", git_ref="main")

    def test_smoke_check_command_is_valid_bash_and_keeps_failures(self):
        captured = []
        with mock.patch.object(self.mm, "_run_shell", side_effect=lambda cmd, **_: captured.append(cmd)), \
             mock.patch.object(self.mm, "_checkout_repo", return_value=self.head):
            self.mm.smoke_check_gpu.local(git_ref="main")
        smoke = [c for c in captured if "check_cooldown_branch.py --gpu" in c]
        self.assertEqual(len(smoke), 1)
        self.assertIn("| tee ", smoke[0])
        subprocess.run(["bash", "-n", "-c", smoke[0]], check=True)
        # With pipefail (as in _run_shell) a failing step must fail the whole pipeline.
        failing = smoke[0].replace("python -u scripts/check_starter.py", "false").split(" | tee ")[0]
        result = subprocess.run(["bash", "-euo", "pipefail", "-c", failing + " | cat"],
                                capture_output=True)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
