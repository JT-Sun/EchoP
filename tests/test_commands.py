"""Test command handling on CPU without initializing the CUDA plugin."""
import runpy
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
reverse = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/SSR/commands.py'))['reverse_command']


class CommandTests(unittest.TestCase):
    def test_converter_order(self):
        for i, target in enumerate([1, 0, 2]):
            cmd = torch.eye(3)[i].reshape(1, 1, 1, 3)
            result = reverse(cmd, 'paper')
            self.assertEqual(result.shape, (1, 3))
            self.assertEqual(torch.nonzero(result[0])[0, 0].item(), target)
            self.assertTrue(torch.equal(reverse(result, 'paper'), cmd.reshape(1, 3)))

    def test_archive(self):
        for row in torch.eye(3):
            cmd = row.reshape(1, 1, 1, 3)
            self.assertTrue(torch.equal(reverse(cmd, 'archive'), cmd.flip(-1).unsqueeze(1)))

    def test_invalid_input(self):
        for cmd in [torch.ones(1, 4), torch.ones(2, 3)]:
            with self.assertRaises(ValueError):
                reverse(cmd, 'paper')
        with self.assertRaises(ValueError):
            reverse(torch.eye(3)[0], 'unknown')

    def test_recipe(self):
        cfg = runpy.run_path(str(ROOT / 'projects/configs/echop.py'))
        model = cfg['model']
        self.assertEqual(cfg['data']['samples_per_gpu'], 1)
        self.assertEqual(cfg['runner']['max_epochs'], 12)
        self.assertEqual(cfg['optimizer']['lr'], 5e-5)
        self.assertEqual(model['echo_mode'], 'paper')
        self.assertEqual(model['loss_bev']['loss_weight'], 0.5)
        self.assertEqual(model['loss_bev_cur']['loss_weight'], 0.1)
        self.assertEqual(model['pts_bbox_head']['loss_plan_reg']['loss_weight'], 1.2)
