"""Exercise the dataset queue without loading nuScenes or constructing a model."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch


@patch("random.shuffle", lambda indices: None)
class HistoryTests(TestCase):
    def setUp(self):
        if find_spec("mmdet3d") is None:
            self.skipTest("Install MMDetection3D to import the nuScenes dataset")
        from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import VADCustomNuScenesDataset
        self.prepare = VADCustomNuScenesDataset.prepare_train_data
        self.dataset = SimpleNamespace(
            queue_length=3, future_offset=3, history_padding="causal",
            data_infos=range(30), filter_empty_gt=False,
            get_data_info=lambda i: dict(frame_idx=i % 10, scene_token=i // 10, index=i),
            pre_pipeline=lambda sample: None,
            pipeline=lambda sample: sample,
            vectormap_pipeline=lambda sample, meta: sample,
            union2one=lambda queue: queue,
        )

    def indices(self, index):
        return [sample["index"] for sample in self.prepare(self.dataset, index)]

    def test_scene_start(self):
        self.assertEqual(self.indices(10), [10, 10, 10, 13])
        self.assertEqual(self.indices(11), [10, 10, 11, 14])

    def test_interior(self):
        self.assertEqual(self.indices(15), [13, 14, 15, 18])

    def test_target_across_scene_boundary(self):
        queue = self.prepare(self.dataset, 19)
        self.assertEqual([s["index"] for s in queue], [17, 18, 19, 19])
        self.assertIsNot(queue[-2], queue[-1])

    def test_archive(self):
        self.dataset.history_padding = "archive"
        self.assertEqual(self.indices(10), [13, 13, 10, 13])
