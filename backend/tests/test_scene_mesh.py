from pathlib import Path
import tempfile
import unittest

from app.scene_geometry import resolve_scene_mesh


class SceneMeshTests(unittest.TestCase):
    def test_explicit_export_resolution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            exported = root / "model/mesh/scene_mesh.ply"
            exported.parent.mkdir(parents=True)
            (exported.parent / "scene_mesh.obj").touch()
            self.assertIsNone(resolve_scene_mesh(root))
            exported.touch()
            self.assertEqual(resolve_scene_mesh(root), exported)
