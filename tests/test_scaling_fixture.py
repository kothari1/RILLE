"""Protect the published fixture bytes used by the CPU and CUDA controls."""

import hashlib
import json
import unittest
from pathlib import Path


class TestScalingFixture(unittest.TestCase):
    def test_manifest_and_asset_digests(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "fixture"
        manifest = (fixture / "manifest.json").read_bytes()
        self.assertEqual(
            hashlib.sha256(manifest).hexdigest(),
            "1463139a158dfd7cb340e388cc49a26e61930f4ddb942ea04b6b05ddb77981b9",
        )
        decoded = json.loads(manifest)
        self.assertEqual(decoded["source"]["provenance"], "project_authored_synthetic")
        self.assertEqual(decoded["source"]["license_spdx"], "MIT")

        for name, entry in decoded["assets"].items():
            with self.subTest(name=name):
                data = (fixture / name).read_bytes()
                self.assertEqual(len(data), entry["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])


if __name__ == "__main__":
    unittest.main()
