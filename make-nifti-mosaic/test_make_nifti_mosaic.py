#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import matplotlib
import numpy as np


sys.path.insert(0, str(Path(__file__).parent))
from make_nifti_mosaic import automatic_axial_views, parse_args, parse_pattern_value


class AutomaticAxialViewTests(unittest.TestCase):
    def test_selected_slices_are_eligible_with_and_without_mask(self):
        overlay = np.zeros((2, 2, 10), dtype=float)
        overlay[:, :, [1, 4, 7, 9]] = 1
        affine = np.eye(4)

        for mask in (None, np.where(overlay > 0, 1, 0)):
            views = automatic_axial_views(
                overlay,
                mask,
                affine,
                n_slices=3,
                min_active_percent=50,
                min_active_voxels=0,
            )
            selected = [view.voxel_index for view in views]
            self.assertEqual(selected, [1, 7, 9])
            self.assertTrue(set(selected).issubset({1, 4, 7, 9}))

    def test_fewer_eligible_slices_are_not_duplicated(self):
        overlay = np.zeros((2, 2, 5), dtype=float)
        overlay[:, :, 2] = 1

        views = automatic_axial_views(
            overlay,
            None,
            np.eye(4),
            n_slices=4,
            min_active_percent=50,
            min_active_voxels=0,
        )

        self.assertEqual([view.voxel_index for view in views], [2])


class ColormapTests(unittest.TestCase):
    def test_registered_colormaps_are_accepted_by_cli_and_patterns(self):
        for name in matplotlib.colormaps:
            with self.subTest(colormap=name):
                argv = [
                    "make_nifti_mosaic.py", "--output", "qc.png",
                    "--underlay-cmap", name, "--overlay-cmap", name,
                ]
                with patch.object(sys, "argv", argv):
                    args = parse_args()
                self.assertEqual(args.underlay_cmap, name)
                self.assertEqual(args.overlay_cmap, name)
                for key in ("underlay_cmap", "overlay_cmap"):
                    self.assertEqual(parse_pattern_value(key, name, "qc"), name)

    def test_unknown_names_identify_the_flag_or_pattern_section(self):
        for key in ("underlay_cmap", "overlay_cmap"):
            with self.subTest(setting=key):
                flag = "--" + key.replace("_", "-")
                argv = ["make_nifti_mosaic.py", "--output", "qc.png", flag, "unknown-cmap"]
                with patch.object(sys, "argv", argv):
                    with self.assertRaisesRegex(
                        ValueError, f"invalid colormap 'unknown-cmap' for {flag}"
                    ):
                        parse_args()
                with self.assertRaisesRegex(
                    ValueError, rf"invalid colormap 'unknown-cmap' for {key} in section \[qc\]"
                ):
                    parse_pattern_value(key, "unknown-cmap", "qc")

    def test_custom_colormap_varies_only_the_red_channel(self):
        colors = matplotlib.colormaps["dark_to_bright_red"](np.linspace(0, 1, 256))
        np.testing.assert_array_equal(colors[:, 1:3], 0)
        self.assertGreater(colors[0, 0], 0)
        self.assertTrue(np.all(np.diff(colors[:, 0]) > 0))
        self.assertEqual(colors[-1, 0], 1)


if __name__ == "__main__":
    unittest.main()
