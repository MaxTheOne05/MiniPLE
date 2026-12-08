"""Offline checks of scripts/modal_miniple.py: no Modal account, no GPU, no cost.

The Modal volume is a temporary directory, `nvidia-smi` and `flock` are stubs, and the
final `train.py` training call is recorded instead of executed. Everything else runs for
real: tag guard, run-directory guard, checkpoint SHA256 check, clean checkout of the
tagged commit, `scripts/train.sh` and its CPU data validation. Data preparation and harvest
tests capture their shell commands instead of running them. Skipped if `modal` is not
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

    # ---- LR pilot on a reduced corpus (LR-PR) -------------------------------------------------

    MINI = dict(data_subdir="mini_200m", stage1_tokens=140_000_000, decay_tokens=60_000_000,
                mix_start_tokens=100_000_000)

    def make_mini(self):
        mini = self.ws / "data" / "mini_200m"
        mini.mkdir(parents=True)
        self.make_data(mini)
        # The synthetic fixture declares tiny budgets; give it the pilot's real ones.
        meta = json.loads((mini / "metadata.json").read_text())
        meta.update({k: v for k, v in self.MINI.items() if k != "data_subdir"})
        (mini / "metadata.json").write_text(json.dumps(meta, indent=1))
        (self.ws / "hashes" / "mini_200m").mkdir(parents=True)
        (self.ws / "hashes" / "mini_200m" / "data_hashes.txt").write_text("mini fixture\n")
        return mini

    def capture_prepare(self, **kw):
        """Run prepare_data_cpu with every shell command captured instead of executed."""
        captured = []

        def fake_shell(cmd, **_):
            captured.append(cmd)
            if cmd.startswith("sha256sum "):  # the hash step: emit the frozen hashes it must contain
                out = Path(cmd.rsplit("> ", 1)[1].strip())
                out.write_text(f"{self.mm.VAL_SHA256}  val_l2.bin\n{self.mm.TOK_SHA256}  tokenizer.json\n")

        with mock.patch.object(self.mm, "_run_shell", side_effect=fake_shell), \
             mock.patch.object(self.mm, "_checkout_repo", return_value=self.head):
            self.mm.prepare_data_cpu.local(git_ref=TAG, **kw)
        return captured

    def test_prepare_default_corpus_command_is_unchanged(self):
        shutil.rmtree(self.ws / "data" / "ultrafineweb_3b")
        self.mm.DATA_DIR.mkdir()  # empty: no metadata.json yet
        cmds = self.capture_prepare()
        prep = [c for c in cmds if "prepare_data.py" in c]
        self.assertEqual(len(prep), 1)
        expected = (f"python -u prepare_data.py --out-dir {self.mm.DATA_DIR} "
                    "--tokenizer-json baselines/validation/tokenizer.json "
                    "--validation-reference baselines/validation/val_l2.bin "
                    f"2>&1 | tee {self.ws / 'hashes'}/prepare.log")
        self.assertEqual(prep[0], expected)  # byte-identical to the 22/11 command
        self.assertNotIn("--stage1-tokens", prep[0])

    def test_prepare_reduced_corpus_uses_its_own_dirs_and_budgets(self):
        cmds = self.capture_prepare(**self.MINI)
        prep = [c for c in cmds if "prepare_data.py" in c][0]
        mini, hashes = self.ws / "data" / "mini_200m", self.ws / "hashes" / "mini_200m"
        self.assertIn(f"--out-dir {mini} --stage1-tokens 140000000 --decay-tokens 60000000 "
                      "--mix-start-tokens 100000000 ", prep)
        self.assertIn(f"tee {hashes}/prepare.log", prep)
        self.assertTrue(all(str(self.mm.DATA_DIR) not in c for c in cmds), cmds)
        self.assertEqual((self.ws / "hashes" / "data_hashes.txt").read_text(), "fixture\n")  # 3B hashes intact

    def test_prepare_refuses_existing_corpus_and_bad_requests(self):
        with self.assertRaisesRegex(RuntimeError, "esiste già"):  # 3B corpus already prepared
            self.capture_prepare()
        self.make_mini()
        with self.assertRaisesRegex(RuntimeError, "esiste già"):
            self.capture_prepare(**self.MINI)
        with self.assertRaisesRegex(RuntimeError, "budget di riferimento"):  # 3B corpus with other budgets
            self.capture_prepare(stage1_tokens=140_000_000)
        with self.assertRaisesRegex(RuntimeError, "plain name"):
            self.capture_prepare(data_subdir="../ultrafineweb_3b")

    def test_default_training_command_keeps_reference_budgets(self):
        self.mm._execute_training(run_id="CD-C0-s9999", git_ref=TAG)
        (cmd,) = self.recorded()
        for name, value in (("--data-dir", str(self.mm.DATA_DIR)), ("--stage1-tokens", "2100000000"),
                            ("--decay-tokens", "900000000"), ("--mix-start-tokens", "1500000000"),
                            ("--warmup-tokens", "10000000"), ("--lr", "6e-4"), ("--muon-lr", "8e-4")):
            self.assertEqual(self.flag(cmd, name), value, name)
        self.assertNotIn("--resume", cmd)
        launch = json.loads((self.ws / "artifacts" / "CD-C0-s9999" / "launch_env.json").read_text())
        self.assertEqual(launch["data_subdir"], "ultrafineweb_3b")

    def test_pilot_training_reaches_train_py_with_reduced_corpus(self):
        mini = self.make_mini()
        self.mm._execute_training(run_id="PILOT-LR-k2-s1337", git_ref=TAG, lr="1.2e-3", muon_lr="1.6e-3",
                                  **self.MINI)
        (cmd,) = self.recorded()
        for name, value in (("--data-dir", str(mini)), ("--stage1-tokens", "140000000"),
                            ("--decay-tokens", "60000000"), ("--mix-start-tokens", "100000000"),
                            ("--warmup-tokens", "10000000"), ("--lr", "1.2e-3"), ("--muon-lr", "1.6e-3"),
                            ("--weight-decay", "0.1"), ("--seed", "1337")):
            self.assertEqual(self.flag(cmd, name), value, name)
        art = self.ws / "artifacts" / "PILOT-LR-k2-s1337"
        launch = json.loads((art / "launch_env.json").read_text())
        self.assertEqual(launch["data_subdir"], "mini_200m")
        self.assertEqual(launch["env"]["DATA_DIR"], str(mini))
        self.assertEqual(launch["env"]["STAGE1_TOKENS"], "140000000")
        self.assertEqual((art / "data_hashes.txt").read_text(), "mini fixture\n")  # pilot's own hashes

    def test_pilot_training_rejections(self):
        with self.assertRaisesRegex(RuntimeError, "budget di riferimento"):
            self.mm._execute_training(run_id="X-s1337", git_ref=TAG, decay_tokens=60_000_000)
        with self.assertRaisesRegex(RuntimeError, "budget di riferimento"):
            self.mm._execute_training(run_id="X-s1337", git_ref=TAG, warmup_tokens=670_000)
        with self.assertRaisesRegex(RuntimeError, "Manca"):  # reduced corpus not prepared yet
            self.mm._execute_training(run_id="X-s1337", git_ref=TAG, **self.MINI)
        self.make_mini()
        with self.assertRaisesRegex(RuntimeError, "partono sempre da zero"):
            self.train("X-s1337", **self.MINI)
        # Reduced corpus with the 3B budgets (flags forgotten): stopped before runs/<ID> exists.
        with self.assertRaisesRegex(RuntimeError, "non corrispondono"):
            self.mm._execute_training(run_id="X-s1337", git_ref=TAG, data_subdir="mini_200m")
        self.assertEqual(self.recorded(), [])
        self.assertFalse((self.ws / "runs" / "X-s1337").exists())

    def capture_harvest(self, run_id, **kw):
        out = self.ws / "runs" / run_id
        out.mkdir(parents=True)
        (out / "final_l3_mix.pt").write_bytes(b"x")
        (out / "metrics.jsonl").write_text(json.dumps({"event": "validation", "step": 1220, "loss": 3.5}) + "\n")
        trunk = self.ws / "runs" / "CD-C0-s1337" / "metrics.jsonl"
        trunk.write_text(json.dumps({"event": "validation", "step": 12750, "loss": 3.2}) + "\n")
        captured = []
        with mock.patch.object(self.mm, "_run_shell", side_effect=lambda cmd, **_: captured.append(cmd)), \
             mock.patch.object(self.mm, "_checkout_repo", return_value=self.head), \
             mock.patch.object(self.mm.subprocess, "check_output", return_value="{}"):
            self.mm._execute_harvest(run_id=run_id, git_ref=TAG, **kw)
        deltas = json.loads((self.ws / "artifacts" / run_id / "window_deltas.json").read_text())
        return captured, deltas

    def test_skip_benchmarks_skips_only_evaluate_py(self):
        mini = self.make_mini()
        cmds, deltas = self.capture_harvest("PILOT-LR-k2-s1337", data_subdir="mini_200m", skip_benchmarks=True)
        loss = [c for c in cmds if "evaluate_loss.py" in c]
        self.assertEqual(len(loss), 2)  # batch 20 and batch 4
        self.assertTrue(all(f"--data-dir {mini} " in c for c in loss))
        self.assertFalse(any("scripts/evaluate.py" in c for c in cmds))
        self.assertTrue(any("loss_plots.py" in c for c in cmds))
        self.assertEqual(deltas["scheduled_validation_points"], {"1220": 3.5})  # no 3B trunk points mixed in
        self.assertTrue(deltas["benchmarks_skipped"])
        # Default harvest still runs the benchmarks on the 3B corpus.
        cmds, deltas = self.capture_harvest("CD-T1-s1337")
        self.assertEqual(sum("scripts/evaluate.py" in c for c in cmds), 1)
        self.assertTrue(all(f"--data-dir {self.mm.DATA_DIR} " in c for c in cmds if "evaluate" in c))
        self.assertEqual(deltas["scheduled_validation_points"], {"1220": 3.5, "12750": 3.2})

    def test_harvest_refuses_a_corpus_different_from_training(self):
        art = self.ws / "artifacts" / "PILOT-LR-k2-s1337"
        art.mkdir(parents=True)
        (art / "launch_env.json").write_text(json.dumps({"data_subdir": "mini_200m"}))
        self.make_mini()
        with self.assertRaisesRegex(RuntimeError, "--data-subdir mini_200m"):  # flag forgotten
            self.capture_harvest("PILOT-LR-k2-s1337")
        # Old 3B launch_env.json files have no data_subdir key: still accepted on the 3B corpus.
        art = self.ws / "artifacts" / "CD-T1-s1337"
        art.mkdir(parents=True)
        (art / "launch_env.json").write_text(json.dumps({"run_id": "CD-T1-s1337"}))
        cmds, _ = self.capture_harvest("CD-T1-s1337")
        self.assertEqual(sum("scripts/evaluate.py" in c for c in cmds), 1)

    def test_modal_entrypoints_forward_every_parameter(self):
        corpus = dict(self.MINI, warmup_tokens=5_000_000)
        train_kw = dict(run_id="R", git_ref=TAG, resume_checkpoint="", decay_shape="pow-1.5", decay_floor="0.1",
                        seed="7", lr="1e-3", muon_lr="2e-3", weight_decay="0.2", resume_sha256="", ple_dim="32",
                        d_ff="4096", d_model="768", n_heads="12", n_kv_heads="3", n_layers="23",
                        attention_pattern="GGLLLGLLLGLLLGLLLGLLLGG", value_residual=True,
                        value_residual_per_head=True, x0_residual=True, unet_skip=True, branch_scale=True,
                        sampled_softmax="off", lr_decay_start_step=10986, ema_decay="0.999",
                        ema_start_frac="0.85", ema_update_every=10, **corpus)
        harvest_kw = dict(trunk_run_id="R", eval_batch_size=8, data_subdir="mini_200m", skip_benchmarks=True)
        with mock.patch.object(self.mm, "_execute_training") as tr, \
             mock.patch.object(self.mm, "_execute_harvest") as hv:
            self.mm.run_and_harvest_gpu.local(**train_kw, **{k: v for k, v in harvest_kw.items()
                                                             if k != "data_subdir"})
            tr.assert_called_once_with(**train_kw)
            hv.assert_called_once_with(run_id="R", git_ref=TAG, **harvest_kw)
            tr.reset_mock(); hv.reset_mock()
            self.mm.run_training_gpu.local(**train_kw)
            tr.assert_called_once_with(**train_kw)
            self.mm.harvest_and_evaluate_gpu.local(run_id="R", git_ref=TAG, **harvest_kw)
            hv.assert_called_once_with(run_id="R", git_ref=TAG, **harvest_kw)

    def test_harvest_requires_the_frozen_validation_file(self):
        mini = self.make_mini()
        (mini / "val_l2.bin").write_bytes(b"not the frozen validation")
        with self.assertRaisesRegex(RuntimeError, "validazione congelata"):
            self.capture_harvest("PILOT-LR-k2-s1337", data_subdir="mini_200m", skip_benchmarks=True)


class ModalRemotePathsTests(unittest.TestCase):
    """Container paths handed to Modal must be POSIX strings, also when launching from Windows."""

    def test_mount_points_are_posix_literals(self):
        import ast
        tree = ast.parse((ROOT / "scripts/modal_miniple.py").read_text(encoding="utf-8"))
        consts = {t.id: n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)}
        mounts = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_local_dir":
                mounts += [k.value for k in node.keywords if k.arg == "remote_path"]
            if isinstance(node, ast.keyword) and node.arg == "volumes" and isinstance(node.value, ast.Dict):
                mounts += node.value.keys
        self.assertEqual(len(mounts), 8)  # 2 images + 6 functions
        for m in mounts:
            # A str(Path(...)) call here becomes a backslash path on Windows: only literals are allowed.
            value = m.value if isinstance(m, ast.Constant) else consts.get(getattr(m, "id", None))
            self.assertIsInstance(value, str, ast.dump(m))
            self.assertTrue(value.startswith("/") and "\\" not in value, value)
        # The failure this guards against: what str(Path) gives on Windows.
        from pathlib import PureWindowsPath
        self.assertEqual(str(PureWindowsPath("/workspace")), "\\workspace")


if __name__ == "__main__":
    unittest.main()
