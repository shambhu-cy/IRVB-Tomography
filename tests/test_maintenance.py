import json
from pathlib import Path
import unittest

import numpy as np

from camera_data import load_camera_frames
from conduction import conduction_bracket_5, conduction_bracket_9
from ray_geometry import trace_ray
from svd_geometry import sampled_geometry_matrix


REPO = Path(__file__).resolve().parents[1]
CAMERA_FIXTURE = Path(__file__).with_name("fixtures") / "camera"


class RayTests(unittest.TestCase):
    edges = np.linspace(-25, 25, 101)
    reported_rays = [
        ((-25, 0), (25, 0), 50),
        ((25, 0), (-25, 0), 50),
        ((25, 20), (-25, -25), np.hypot(50, 45)),
    ]

    def test_reported_rays_keep_their_full_length(self):
        for start, end, expected in self.reported_rays:
            with self.subTest(start=start, end=end):
                lengths = trace_ray(start, end, self.edges, self.edges)
                self.assertAlmostEqual(lengths.sum(), expected, places=12)

    def test_reversal_preserves_every_pixel_length(self):
        rays = self.reported_rays + [((0, 25), (0, -25), 50)]
        for start, end, _ in rays:
            with self.subTest(start=start, end=end):
                np.testing.assert_array_equal(
                    trace_ray(start, end, self.edges, self.edges),
                    trace_ray(end, start, self.edges, self.edges),
                )

    def test_unit_emissivity_projects_to_distance_inside_grid(self):
        rays = self.reported_rays + [
            ((-30, 0), (5, 0), 30),
            ((0, -2), (0, 3), 5),
            ((-30, 25), (30, 25), 50),
            ((-30, -25), (30, -25), 50),
            ((-30, 30), (30, 30), 0),
            ((1, 1), (1, 1), 0),
        ]
        matrix = np.stack([
            trace_ray(start, end, self.edges, self.edges) for start, end, _ in rays
        ])
        np.testing.assert_allclose(
            matrix @ np.ones(10000), [length for _, _, length in rays],
            atol=1e-12, rtol=0,
        )


class CameraTests(unittest.TestCase):
    def test_numeric_order_and_first_frames_background(self):
        files, background, frames = load_camera_frames(
            CAMERA_FIXTURE, frame_shape=(2, 3), background_count=2
        )
        self.assertEqual(files, ["frame_1.csv", "frame_2.csv", "frame_10.csv"])
        np.testing.assert_array_equal(background, [[2, 3, 4], [5, 6, 7]])
        np.testing.assert_array_equal(frames, np.broadcast_to(
            [[[-1]], [[1]], [[8]]], (3, 2, 3)
        ))

    def test_missing_background_frames(self):
        with self.assertRaisesRegex(ValueError, "need 5 background frames, found 3"):
            load_camera_frames(CAMERA_FIXTURE, frame_shape=(2, 3))

    def test_wrong_frame_shape(self):
        with self.assertRaisesRegex(
            ValueError, r"frame_1.csv: expected shape \(128, 160\), got \(2, 3\)"
        ):
            load_camera_frames(CAMERA_FIXTURE, background_count=2)


class ConductionTests(unittest.TestCase):
    def test_constant_field(self):
        for bracket in (conduction_bracket_5, conduction_bracket_9):
            with self.subTest(bracket=bracket.__name__):
                np.testing.assert_array_equal(bracket(np.full((4, 6), 42.0)), np.zeros((2, 4)))

    def test_quadratic_field(self):
        y, x = np.indices((4, 6))
        for bracket in (conduction_bracket_5, conduction_bracket_9):
            with self.subTest(bracket=bracket.__name__):
                np.testing.assert_array_equal(bracket(x**2 + y**2), np.full((2, 4), -4.0))


class ReconstructionTests(unittest.TestCase):
    def test_sampled_geometry_preserves_pixel_order_and_sample_weights(self):
        rays = [((25, -25), (-25, -25)), ((25, -25), (25, 25)), ((25, 25), (25, 25))]
        matrix = sampled_geometry_matrix(rays, n=3, samples=5)
        expected = np.array([
            [20, 20, 10, 0, 0, 0, 0, 0, 0],
            [0, 0, 20, 0, 0, 20, 0, 0, 10],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
        ])
        np.testing.assert_array_equal(matrix.toarray(), expected)

    def test_sart_rmse_rejects_incompatible_grids(self):
        notebook = json.loads((REPO / "art_sart_siddon45.ipynb").read_text())
        source = "".join(notebook["cells"][22]["source"])
        extent = (-25, 25, -25, 25)
        for image, bounds, error in [
            (np.zeros((1, 2)), extent, "grid shape mismatch"),
            (np.zeros((2, 2)), (-20, 20, -25, 25), "grid extent mismatch"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                exec(source, {
                    "np": np,
                    "sart_reference": np.zeros((2, 2)),
                    "sart_reference_extent": extent,
                    "sart_reconstruction": image,
                    "sart_reconstruction_extent": bounds,
                })
