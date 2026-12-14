import runpy
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
validate = runpy.run_path(str(ROOT / 'tools/bench2drive/evaluate.py'))['validate_routes']


class RouteTests(unittest.TestCase):
    def test_count_and_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / 'routes.xml'
            xml.write_text('<routes><route id="1"/><route id="2"/></routes>')
            self.assertEqual(validate(xml, 2), ['1', '2'])
            with self.assertRaises(ValueError):
                validate(xml, 220)
            xml.write_text('<routes><route id="1"/><route id="1"/></routes>')
            with self.assertRaises(ValueError):
                validate(xml, 2)
