"""Exercise the optional docs job without adding a runtime dependency."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("packready"), "requires the docs CI environment")
class MarkdownLinksTest(unittest.TestCase):
    def test_local_image_rename(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "README.md").write_text(
                "[external](https://example.invalid)\n![plot](plot.png)\n",
                encoding="utf-8",
            )
            image = root / "plot.png"
            image.touch()
            command = ["packready", "check-links", folder]
            subprocess.run(command, check=True, capture_output=True)
            image.rename(root / "renamed.png")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("plot.png", result.stdout)
            self.assertIn("README.md:2", result.stdout)
