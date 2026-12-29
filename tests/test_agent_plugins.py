"""The three host adapters share one non-destructive, file-based skill."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins"
SKILL = Path("skills/xslim-tune/SKILL.md")


class AgentPluginsTest(unittest.TestCase):
    def test_manifests_resolve_to_one_bundle_and_plugin_version(self):
        version = json.loads((PLUGIN_DIR / "xslim/.codex-plugin/plugin.json").read_text())["version"]
        self.assertEqual(version, (PLUGIN_DIR.parent / "VERSION_NUMBER").read_text().strip())
        for host, marketplace in (("claude", ".claude-plugin"), ("codex", ".agents/plugins")):
            manifest = json.loads((PLUGIN_DIR / marketplace / "marketplace.json").read_text())
            entry, = manifest["plugins"]
            location = entry["source"] if host == "claude" else entry["source"]["path"]
            root = (PLUGIN_DIR / location).resolve()
            self.assertEqual(PLUGIN_DIR / "xslim", root)
            plugin = json.loads((root / f".{host}-plugin/plugin.json").read_text())
            self.assertEqual("xslim", plugin["name"])
            self.assertEqual(entry["name"], plugin["name"])
            self.assertEqual((version, version), (plugin["version"], entry["version"]))
            if host == "codex":
                self.assertEqual(root / "skills", root / plugin["skills"])
        content = (root / SKILL).read_text(encoding="utf-8")
        self.assertTrue(content.startswith("---\nname: xslim-tune\ndescription:"))
        self.assertIn("xslim capabilities --json", content)
        self.assertIn("业务精度未验证", content)
        self.assertIn("detection.coco_bbox", content)
        self.assertIn("--recipe base/conv-budget", content)

    def install(self, project, *args):
        return subprocess.run([sys.executable, str(PLUGIN_DIR / "install.py"), "--project", str(project), *args],
                              capture_output=True, text=True)

    def test_project_installer_idempotent_and_refuses_to_overwrite_local_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            for _ in range(2):
                result = self.install(project, "--host", "all")
                self.assertEqual(0, result.returncode, result.stderr)
            paths = [project / directory / SKILL for directory in (".dsh", ".agents", ".claude")]
            source = (PLUGIN_DIR / "xslim" / SKILL).read_bytes()
            for path in paths:
                self.assertEqual(source, path.read_bytes())
            paths[0].unlink()
            paths[2].write_text("local edits")
            self.assertNotEqual(0, self.install(project, "--host", "all").returncode)
            self.assertFalse(paths[0].exists())
            self.assertEqual("local edits", paths[2].read_text())

    def test_dsh_installer_rejects_redirected_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            project, elsewhere = Path(folder) / "project", Path(folder) / "other"
            project.mkdir()
            elsewhere.mkdir()
            (project / ".dsh").symlink_to(elsewhere, target_is_directory=True)
            self.assertNotEqual(0, self.install(project, "--host", "dsh").returncode)
            self.assertFalse(any(elsewhere.iterdir()))
