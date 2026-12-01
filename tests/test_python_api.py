"""Exercise the programmatic workflows with and without optional dependencies."""

import importlib.metadata
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import rille


def has_demo_drive() -> bool:
    try:
        return (
            importlib.metadata.version("mujoco") == "3.3.7"
            and importlib.metadata.version("numpy") == "2.2.6"
        )
    except importlib.metadata.PackageNotFoundError:
        return False


class TestPythonAPI(unittest.TestCase):
    def test_generate_replay_and_tamper_refusal_without_site_packages(self):
        code = textwrap.dedent(
            """
            import sys
            from pathlib import Path

            sys.path.insert(0, sys.argv[1])
            from rille import generate_example, replay_example
            assert "rille.companion" not in sys.modules

            fixture = generate_example("observed", cases=("across-seam",))
            assert fixture["cases"] == ["across-seam"]
            receipt = replay_example("observed/fixture.json", Path("replayed"))
            assert receipt["matched_artifacts"] == len(fixture["artifacts"])
            assert Path("observed/west.obj").read_bytes() == Path("replayed/west.obj").read_bytes()
            assert not {"mujoco", "numpy", "warp", "pxr"} & sys.modules.keys()

            with Path("observed/west.obj").open("ab") as asset:
                asset.write(b"\\n# changed\\n")
            try:
                replay_example("observed/fixture.json", "invalid")
            except ValueError as error:
                assert "digest differs" in str(error)
            else:
                raise AssertionError("Replayed tampered terrain")
            assert not Path("invalid").exists()
            """
        )
        package_root = Path(rille.__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-c", code, str(package_root)],
                cwd=work,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_rover_templates_are_independent(self):
        guest = rille.rover_profiles(custom=True)
        guest["profiles"]["byor-survey-proxy"]["body_mass_kg"] = 20.0
        fresh = rille.rover_profiles(custom=True)
        self.assertEqual(fresh["profiles"]["byor-survey-proxy"]["body_mass_kg"], 19)
        self.assertIn("compact-four", rille.rover_profiles()["profiles"])

    @unittest.skipUnless(has_demo_drive(), "Requires the exact demo drive environment")
    def test_drive_an_edited_guest_profile(self):
        profiles = rille.rover_profiles(custom=True)
        guest = profiles["profiles"].pop("byor-survey-proxy")
        guest["body_mass_kg"] = 19.5
        profiles["profiles"]["field-rover"] = guest
        with tempfile.TemporaryDirectory() as work:
            bundle = Path(work) / "terrain"
            manifest = rille.export_scene(bundle, profiles=profiles)
            receipt = rille.drive_rover(str(bundle), "field-rover")
        self.assertEqual(receipt["rover_id"], "field-rover")
        self.assertEqual(receipt["device"], "CPU")
        self.assertEqual(
            receipt["rover_profile_asset_sha256"],
            manifest["assets"]["rover-profiles.json"]["sha256"],
        )
        self.assertTrue(receipt["passed"], receipt["checks"])
        self.assertTrue(receipt["checks"]["bound_sensor_mounts"])
        self.assertEqual(
            {sample["kind"] for sample in receipt["sensor_mount_readback"]["stopped"]},
            {"camera", "imu"},
        )


if __name__ == "__main__":
    unittest.main()
