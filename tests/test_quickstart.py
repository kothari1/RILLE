"""Exercise installed entry points with a fresh working directory."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestQuickstart(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def command(self, module, *args):
        return subprocess.run(
            [sys.executable, "-I", "-m", module, *args],
            cwd=self.work,
            capture_output=True,
            text=True,
            check=False,
        )

    def check_passed(self, result):
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_example_replay_and_tamper_refusal(self):
        self.check_passed(self.command("rille", "--example", "--output", "demo"))
        self.check_passed(
            self.command("rille", "--replay", "demo/fixture.json", "--output", "replay")
        )
        original = self.work / "demo"
        replay = self.work / "replay"
        source_mesh = original / "west.obj"
        self.assertEqual(source_mesh.read_bytes(), (replay / "west.obj").read_bytes())

        source_mesh.write_bytes(source_mesh.read_bytes() + b"\n# changed\n")
        refused = self.command("rille", "--replay", "demo/fixture.json", "--output", "invalid")
        self.assertNotEqual(refused.returncode, 0)
        self.assertFalse((self.work / "invalid").exists())

    def test_packaged_guest_profile_can_be_copied_without_extras(self):
        self.check_passed(
            self.command("rille.scene_cli", "profiles", "--custom", "--output", "guest.json")
        )
        profile = self.work / "guest.json"
        decoded = json.loads(profile.read_bytes())
        self.assertIn("byor-survey-proxy", json.dumps(decoded))
        unchanged = profile.read_bytes()
        refused = self.command("rille.scene_cli", "profiles", "--output", "guest.json")
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(profile.read_bytes(), unchanged)


if __name__ == "__main__":
    unittest.main()
