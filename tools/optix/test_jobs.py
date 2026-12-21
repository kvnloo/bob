"""Cross-job OptiX session reuse, driven through the real CLI against a stub library.

The stub (testdata/stub_optix.c) follows the session rules in scene.h. These tests
prove the Python lifecycle: when sessions open, close and carry over. They do not
prove CUDA or OptiX behaviour. Bob scene evaluation is real and needs a Bob binary.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUB = HERE / "testdata" / "stub_optix.c"
HAVE_BOB = bool(os.environ.get("BOB") or shutil.which("bob"))
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"


def script(side, size=24, spp=2):
    return (
        f"part=box({side},1,1)\nworld(color=(1,1,1))\n"
        f"render(size={size},ground=false,spp={spp},bounces=1,denoise=false)\n"
    )


@unittest.skipUnless(HAVE_BOB and shutil.which("cc"), "needs a Bob binary and a C compiler")
class JobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build = tempfile.TemporaryDirectory()
        build = Path(cls._build.name)
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-o", str(build / "bob_optix.so"), str(STUB)], check=True
        )
        (build / "pathtrace.ptx").write_bytes(b"stub ptx")
        cls.build = build

    @classmethod
    def tearDownClass(cls):
        cls._build.cleanup()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.log = self.dir / "stub.log"

    def cli(self, *args, stdin=None, **env):
        env = {
            **os.environ,
            "BOB_OPTIX_BUILD_DIR": str(self.build),
            "STUB_LOG": str(self.log),
            **env,
        }
        return subprocess.run(
            [sys.executable, str(HERE / "bob_gpu.py"), "render", *args],
            capture_output=True,
            input=stdin,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )

    def scene(self, name, side, **kw):
        path = self.dir / f"{name}.pipe"
        path.write_text(script(side, **kw), encoding="utf-8")
        return path

    def jobs(self, *entries):
        path = self.dir / "jobs.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
        return path

    def job(self, name, side, **extra):
        return {
            "script": str(self.scene(name, side)),
            "out": str(self.dir / f"{name}.png"),
            **extra,
        }

    def events(self):
        if not self.log.exists():
            return []
        return [line.split()[0] for line in self.log.read_text().splitlines()]

    @staticmethod
    def lines(proc):
        return [json.loads(line) for line in proc.stdout.splitlines()]

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def test_default_single_job_is_unchanged(self):
        job = self.job("a", 1.0)
        proc = self.cli("--json", "--out", job["out"], job["script"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertNotIn("session", report)
        self.assertNotIn("job", report)
        self.assertEqual(self.events(), ["init", "frame", "close"])

    def test_reuse_shares_one_session_without_sharing_scenes(self):
        entries = [self.job(n, s) for n, s in (("a", 1.0), ("b", 2.0), ("c", 3.0), ("a2", 1.0))]
        proc = self.cli("--jobs", str(self.jobs(*entries)), "--reuse-session", "8")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        *reports, summary = self.lines(proc)
        self.assertEqual([r["job"] for r in reports], [0, 1, 2, 3])
        self.assertEqual([r["session"]["reused"] for r in reports], [False, True, True, True])
        self.assertEqual([r["init_ms"] for r in reports], [5, 0, 0, 0])
        self.assertEqual((summary["jobs"], summary["failed"], summary["session_inits"]), (4, 0, 1))
        self.assertEqual(self.events(), ["init", *["frame"] * 4, "close"])
        # Distinct scenes give distinct pixels. A repeated scene repeats, so nothing is stale.
        hashes = [self.sha(e["out"]) for e in entries]
        self.assertEqual(len(set(hashes[:3])), 3)
        self.assertEqual(hashes[0], hashes[3])
        # Each output equals the same scene rendered alone in a fresh process.
        for entry in entries:
            alone = self.dir / "alone.png"
            self.assertEqual(
                self.cli("--out", str(alone), entry["script"]).returncode,
                0,
            )
            self.assertEqual(self.sha(alone), self.sha(entry["out"]))

    def test_reuse_is_off_by_default(self):
        entries = [self.job(n, s) for n, s in (("a", 1.0), ("b", 2.0), ("c", 3.0))]
        proc = self.cli("--jobs", str(self.jobs(*entries)))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        *reports, summary = self.lines(proc)
        self.assertEqual([r["session"]["reused"] for r in reports], [False] * 3)
        self.assertEqual(summary["session_inits"], 3)
        self.assertEqual(self.events(), ["init", "frame", "close"] * 3)

    def test_session_is_bounded(self):
        entries = [self.job(f"j{i}", 1.0 + i) for i in range(5)]
        proc = self.cli("--jobs", str(self.jobs(*entries)), "--reuse-session", "2")
        *reports, summary = self.lines(proc)
        self.assertEqual([r["session"]["reused"] for r in reports], [False, True] * 2 + [False])
        self.assertEqual(summary["session_inits"], 3)
        self.assertEqual(
            self.events(), ["init", "frame", "frame", "close"] * 2 + ["init", "frame", "close"]
        )

    def test_device_change_closes_the_session(self):
        entries = [
            self.job("a", 1.0, device=0),
            self.job("b", 2.0, device=0),
            self.job("c", 3.0, device=1),
            self.job("d", 4.0, device=0),
        ]
        proc = self.cli("--jobs", str(self.jobs(*entries)), "--reuse-session", "9")
        *reports, summary = self.lines(proc)
        self.assertEqual([r["ordinal"] for r in reports], [0, 0, 1, 0])
        self.assertEqual([r["session"]["reused"] for r in reports], [False, True, False, False])
        self.assertEqual(summary["session_inits"], 3)

    def test_gpu_failure_closes_session_and_next_job_recovers(self):
        bad = self.job("bad", 2.0, size="13x9")
        Path(bad["out"]).write_bytes(b"old")
        entries = [self.job("a", 1.0), bad, self.job("c", 3.0)]
        proc = self.cli("--jobs", str(self.jobs(*entries)), "--reuse-session", "9")
        self.assertEqual(proc.returncode, 1)
        a, b, c, summary = self.lines(proc)
        self.assertTrue(a["ok"] and c["ok"])
        self.assertFalse(b["ok"])
        self.assertIn("launch failure", b["error"])
        self.assertEqual(b["job"], 1)
        self.assertFalse(c["session"]["reused"])
        self.assertEqual((summary["failed"], summary["session_inits"]), (1, 2))
        self.assertEqual(Path(bad["out"]).read_bytes(), b"old")
        self.assertEqual(self.events(), ["init", "frame", "gpu_error", "init", "frame", "close"])

    def test_native_rejection_restarts_the_session(self):
        # The library may keep its handle after a rejected frame. Bob closes it
        # anyway, because a failed job must not leave state for the next one.
        entries = [self.job("a", 1.0), self.job("bad", 2.0, size="17x9"), self.job("c", 3.0)]
        proc = self.cli("--jobs", str(self.jobs(*entries)), "--reuse-session", "9")
        _, b, c, _ = self.lines(proc)
        self.assertFalse(b["ok"])
        self.assertFalse(c["session"]["reused"])
        self.assertEqual(self.events(), ["init", "frame", "close", "init", "frame", "close"])

    def test_scene_error_keeps_the_session(self):
        entries = [self.job("a", 1.0), self.job("bad", 2.0, spp=0), self.job("c", 3.0)]
        proc = self.cli("--jobs", str(self.jobs(*entries)), "--reuse-session", "9")
        self.assertEqual(proc.returncode, 1)
        _, b, c, summary = self.lines(proc)
        self.assertFalse(b["ok"])
        self.assertIn("samples", b["error"])
        self.assertTrue(c["session"]["reused"])
        self.assertEqual(summary["session_inits"], 1)
        self.assertEqual(self.events(), ["init", "frame", "frame", "close"])

    def test_bad_manifest_runs_nothing(self):
        good = self.job("a", 1.0)
        cases = {
            "unknown key": [{**good, "cache": True}],
            "wrong type": [{**good, "spp": "4"}],
            "missing out": [{"script": good["script"]}],
            "repeated out": [good, {**self.job("b", 2.0), "out": good["out"]}],
            "bad device": [{**good, "device": -1}],
        }
        for label, entries in cases.items():
            with self.subTest(label):
                proc = self.cli("--jobs", str(self.jobs(*entries)))
                self.assertEqual(proc.returncode, 1)
                self.assertFalse(json.loads(proc.stdout)["ok"])
                self.assertEqual(self.events(), [])
        empty = self.dir / "empty.jsonl"
        empty.write_text("\n")
        self.assertEqual(self.cli("--jobs", str(empty)).returncode, 1)

    def test_flag_conflicts(self):
        job = self.job("a", 1.0)
        for args in (
            ["--reuse-session", "4", "--out", job["out"], job["script"]],
            ["--jobs", str(self.jobs(job)), "--out", job["out"]],
            ["--jobs", str(self.jobs(job)), "--reuse-session", "-1"],
        ):
            with self.subTest(args=args):
                self.assertEqual(self.cli(*args).returncode, 2)
        self.assertEqual(self.cli("--out", job["out"]).returncode, 2)

    def test_stdin_manifest_and_defaults(self):
        entries = [self.job("a", 1.0), self.job("b", 2.0, size="16x8")]
        text = "".join(json.dumps(e) + "\n" for e in entries)
        proc = self.cli("--jobs", "-", "--size", "20x10", stdin=text)
        a, b, _ = self.lines(proc)
        self.assertEqual((a["width"], b["width"]), (20, 16))

    def test_close_failure_stops_the_batch(self):
        entries = [self.job(n, s) for n, s in (("a", 1.0), ("b", 2.0), ("c", 3.0))]
        proc = self.cli("--jobs", str(self.jobs(*entries)), STUB_CLOSE_FAIL="1")
        self.assertEqual(proc.returncode, 1)
        *reports, summary = self.lines(proc)
        self.assertEqual(len(reports), 1)
        self.assertIn("later jobs skipped", reports[0]["error"])
        self.assertEqual((summary["jobs"], summary["failed"]), (3, 3))
        self.assertEqual(self.events().count("frame"), 1)


if __name__ == "__main__":
    unittest.main()
