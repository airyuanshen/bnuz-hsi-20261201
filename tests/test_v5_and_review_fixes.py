"""Unit tests for v4/v5 canopy & roof-veto rules and code-review fixes."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bnuz_hsi.data.canopy import (
    GRASS,
    TREE,
    neighborhood_heights,
    refine_labels,
    refine_map,
)
from bnuz_hsi.data.roof_veto import ROOF, SPARSE, revise_roof, roof_cutoff, spectral_support
from bnuz_hsi.engine.predictor import _forward_with_optional_tta
from bnuz_hsi.models.networks import CNN2D, MultiScaleSSRN
import vram_guard


class TestCanopyAndRoofVeto(unittest.TestCase):
    def test_radius_zero_sanitizes_negative_heights(self):
        grid = np.array([[-5.0, 0.5], [4.0, np.nan]], dtype=np.float32)
        upper, lower = neighborhood_heights(grid, radius=0)
        self.assertTrue(np.isnan(upper[0, 0]))
        self.assertTrue(np.isnan(upper[1, 1]))
        self.assertAlmostEqual(float(upper[0, 1]), 0.5)
        self.assertAlmostEqual(float(lower[1, 0]), 4.0)

    def test_partial_tree_support_and_label_refinement(self):
        # 7x7 grid with radius=1 disk (size=5): center + 3 of 4 neighbors <= 1m -> 4/5 = 0.80 >= 0.75
        grid = np.full((7, 7), 0.5, dtype=np.float32)
        grid[3, 4] = 2.0  # one tall neighbor inside radius=1 disk around (3, 3)
        labels = np.full((7, 7), TREE, dtype=np.uint8)
        labels[0, 0] = 1  # water must never change

        u_strict, l_strict = neighborhood_heights(grid, radius=1, tree_support=1.0)
        out_strict = refine_labels(labels, u_strict, l_strict)
        self.assertEqual(int(out_strict[3, 3]), TREE)  # strict keeps TREE because neighbor=2.0m

        u_rel, l_rel = neighborhood_heights(grid, radius=1, tree_support=0.75)
        out_rel = refine_labels(labels, u_rel, l_rel)
        self.assertEqual(int(out_rel[3, 3]), GRASS)  # 4/5 = 80% >= 75% flips to GRASS
        self.assertEqual(int(out_rel[0, 0]), 1)

    def test_refine_map_handles_minisblack_geotiff_and_writes_colormap(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            tf = from_origin(113.5, 22.35, 1e-5, 1e-5)
            v3_p, chm_p, out_p = t / "v3.tif", t / "chm.tif", t / "out.tif"
            labels = np.full((9, 9), TREE, dtype=np.uint8)
            chm = np.full((9, 9), 0.2, dtype=np.float32)
            with rasterio.open(
                v3_p, "w", driver="GTiff", height=9, width=9, count=1,
                dtype="uint8", crs="EPSG:4326", transform=tf, nodata=0, photometric="minisblack",
            ) as dst:
                dst.write(labels, 1)
            with rasterio.open(
                chm_p, "w", driver="GTiff", height=9, width=9, count=1,
                dtype="float32", crs="EPSG:4326", transform=tf, nodata=-9999.0,
            ) as dst:
                dst.write(chm, 1)

            rep = refine_map(v3_p, chm_p, out_p, radius=1)
            self.assertTrue(out_p.exists())
            self.assertTrue(out_p.with_suffix(".json").exists())
            self.assertGreater(rep["tree_to_grass"], 0)
            with rasterio.open(out_p) as ds:
                self.assertEqual(ds.nodata, 0)
                self.assertIn(GRASS, ds.colormap(1))

    def test_roof_cutoff_quantile_one_and_equal_roi_weighting(self):
        # ROI 1 has 100 pixels at 0.01; ROI 2 has 1 pixel at 0.50 -> equal ROI weight => median jumps cleanly
        red_edge = np.array([0.01] * 100 + [0.50], dtype=np.float32)
        truth = np.full(101, ROOF, dtype=np.int32)
        roi = np.array([1] * 100 + [2], dtype=np.int32)
        train = np.ones(101, dtype=bool)
        self.assertAlmostEqual(roof_cutoff(red_edge, truth, roi, train, quantile=1.0), 0.50, places=5)
        self.assertAlmostEqual(roof_cutoff(red_edge, truth, roi, train, quantile=0.60), 0.50, places=5)
        self.assertEqual(roof_cutoff(red_edge, truth, roi, np.zeros(101, dtype=bool)), np.inf)

    def test_spectral_support_and_revise_roof(self):
        feats = np.array([
            [0.35, 0.12, 0.20, 0.05],  # passes all gates
            [0.15, 0.12, 0.20, 0.05],  # NDVI too low
            [0.35, 0.08, 0.20, 0.05],  # red_edge below cutoff
            [0.35, 0.12, 0.20, -0.01], # valley non-positive
        ], dtype=np.float32)
        sup = spectral_support(feats, cutoff=0.10)
        self.assertEqual(sup.tolist(), [True, False, False, False])
        labels = np.array([ROOF, ROOF, TREE, 0], dtype=np.uint8)
        out = revise_roof(labels, np.array([1, 0, 1, 1], dtype=np.uint8))
        self.assertEqual(out.tolist(), [SPARSE, ROOF, TREE, 0])


class TestStatelessTTAAndGuard(unittest.TestCase):
    def test_tta_supports_cnn2d_and_mssrn_without_class_mutation(self):
        torch.manual_seed(0)
        orig_cnn_fw = CNN2D.forward
        orig_ms_fw = MultiScaleSSRN.forward

        for net_cls, ps in ((CNN2D, 15), (MultiScaleSSRN, 29)):
            net = net_cls(12, 10).eval()
            x = torch.randn(2, 12, ps, ps)
            x_rot = torch.rot90(x, 1, dims=[2, 3])
            x_flip = torch.flip(x, dims=[3])
            with torch.inference_mode():
                y0 = _forward_with_optional_tta(net, x, tta=True)
                y_rot = _forward_with_optional_tta(net, x_rot, tta=True)
                y_flip = _forward_with_optional_tta(net, x_flip, tta=True)
            self.assertTrue(torch.allclose(y0, y_rot, atol=1e-5))
            self.assertTrue(torch.allclose(y0, y_flip, atol=1e-5))

        # Class forward methods must remain completely untouched
        self.assertIs(CNN2D.forward, orig_cnn_fw)
        self.assertIs(MultiScaleSSRN.forward, orig_ms_fw)

    def test_vram_guard_gpu_scoping(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-abc123"}, clear=True):
            self.assertEqual(vram_guard._target_gpu_id(), "GPU-abc123")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1", "SLURM_STEP_GPUS": "2"}, clear=True):
            self.assertEqual(vram_guard._target_gpu_id(), "2")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(vram_guard._target_gpu_id())


if __name__ == "__main__":
    unittest.main(verbosity=2)
