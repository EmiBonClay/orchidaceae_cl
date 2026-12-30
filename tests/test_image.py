import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import ImageSample


class ImageSampleTests(unittest.TestCase):
    def setUp(self):
        self.pixels = np.array(
            [
                [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
            ],
            dtype=np.uint8,
        )
        self.image = ImageSample(self.pixels, label="Gavilea")

    def test_load_resize_and_feature_vector(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flower.png"
            self.image.save(path)

            loaded = ImageSample.load(path, label="Gavilea")
            resized = loaded.resize((4, 3))
            features = resized.to_feature_vector()

        np.testing.assert_array_equal(loaded.pixels, self.pixels)
        self.assertEqual(loaded.shape, (2, 3, 3))
        self.assertEqual(resized.shape, (3, 4, 3))
        self.assertEqual(resized.label, "Gavilea")
        self.assertEqual(features.shape, (36,))
        self.assertEqual(features.dtype, np.float32)
        self.assertGreaterEqual(float(features.min()), 0.0)
        self.assertLessEqual(float(features.max()), 1.0)

    def test_grayscale_and_crop_keep_the_label(self):
        grayscale = self.image.grayscale()
        cropped = self.image.crop((1, 0, 3, 2))

        self.assertEqual(grayscale.shape, (2, 3))
        self.assertEqual(cropped.shape, (2, 2, 3))
        self.assertEqual(grayscale.label, "Gavilea")
        self.assertEqual(cropped.label, "Gavilea")
        np.testing.assert_array_equal(self.image.pixels, self.pixels)

    def test_dominant_colors_are_ordered_by_pixel_share(self):
        pixels = np.empty((4, 4, 3), dtype=np.uint8)
        pixels[:3] = [20, 40, 220]
        pixels[3] = [230, 30, 10]
        image = ImageSample(pixels)

        colors, percentages = image.dominant_colors(clusters=6)

        np.testing.assert_array_equal(
            colors,
            np.array([[20, 40, 220], [230, 30, 10]], dtype=np.uint8),
        )
        np.testing.assert_allclose(percentages, [75.0, 25.0])

    def test_dominant_colors_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.image.dominant_colors(clusters=0)
        with self.assertRaises(ValueError):
            self.image.grayscale().dominant_colors()

    def test_quantize_colors_maps_pixels_to_dominant_centers(self):
        pixels = np.empty((8, 8, 3), dtype=np.uint8)
        pixels[:, :4] = [20, 40, 220]
        pixels[:, 4:] = [230, 30, 10]
        image = ImageSample(pixels, label="Gavilea")

        quantized = image.quantize_colors(clusters=6)
        output_colors = np.unique(quantized.pixels.reshape(-1, 3), axis=0)

        self.assertEqual(quantized.shape, image.shape)
        self.assertEqual(quantized.label, "Gavilea")
        np.testing.assert_array_equal(
            output_colors, np.unique(pixels.reshape(-1, 3), axis=0)
        )

    def test_quantize_colors_rejects_grayscale_images(self):
        with self.assertRaises(ValueError):
            self.image.grayscale().quantize_colors()

    def test_canny_edges_return_a_labeled_grayscale_image(self):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[8:24, 8:24] = 255
        image = ImageSample(pixels, label="Gavilea")

        edges = image.canny_edges()

        self.assertEqual(edges.shape, (32, 32))
        self.assertEqual(edges.label, "Gavilea")
        self.assertEqual(int(edges.pixels[0, 0]), 255)
        self.assertGreater(np.count_nonzero(edges.pixels == 0), 0)
        self.assertTrue(set(np.unique(edges.pixels)).issubset({0, 255}))

    def test_canny_edges_reject_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            self.image.canny_edges(lower_threshold=200, upper_threshold=100)
        with self.assertRaises(ValueError):
            self.image.canny_edges(upper_threshold=256)

    def test_difference_of_gaussians_returns_binary_edges(self):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[8:24, 8:24] = 255
        image = ImageSample(pixels, label="Gavilea")

        edges = image.difference_of_gaussians()

        self.assertEqual(edges.shape, (32, 32))
        self.assertEqual(edges.label, "Gavilea")
        self.assertEqual(int(edges.pixels[0, 0]), 255)
        self.assertGreater(np.count_nonzero(edges.pixels == 0), 0)
        self.assertTrue(set(np.unique(edges.pixels)).issubset({0, 255}))

    def test_difference_of_gaussians_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            self.image.difference_of_gaussians(sigma_small=2.0, sigma_large=1.0)
        with self.assertRaises(ValueError):
            self.image.difference_of_gaussians(threshold=256)

    def test_laplacian_of_gaussian_returns_binary_edges_near_the_boundary(self):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[8:24, 8:24] = 255
        image = ImageSample(pixels, label="Gavilea")

        edges = image.laplacian_of_gaussian()

        self.assertEqual(edges.shape, (32, 32))
        self.assertEqual(edges.label, "Gavilea")
        self.assertEqual(int(edges.pixels[0, 0]), 255)
        self.assertEqual(int(edges.pixels[16, 16]), 255)
        self.assertTrue(set(np.unique(edges.pixels)).issubset({0, 255}))
        edge_rows, edge_columns = np.nonzero(edges.pixels == 0)
        self.assertGreater(edge_rows.size, 0)
        self.assertTrue(np.all((edge_rows >= 6) & (edge_rows <= 25)))
        self.assertTrue(np.all((edge_columns >= 6) & (edge_columns <= 25)))

    def test_laplacian_of_gaussian_threshold_removes_weak_edges(self):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[:, 16:] = 12
        image = ImageSample(pixels)

        self.assertGreater(
            np.count_nonzero(image.laplacian_of_gaussian(threshold=0).pixels == 0),
            0,
        )
        self.assertEqual(
            np.count_nonzero(image.laplacian_of_gaussian(threshold=64).pixels == 0),
            0,
        )

    def test_laplacian_of_gaussian_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            self.image.laplacian_of_gaussian(sigma=0)
        with self.assertRaises(ValueError):
            self.image.laplacian_of_gaussian(threshold=256)

    def test_invalid_images_and_crop_boxes_are_rejected(self):
        with self.assertRaises(ValueError):
            ImageSample(np.zeros((2, 3, 2), dtype=np.uint8))

        with self.assertRaises(ValueError):
            self.image.crop((0, 0, 4, 2))

    def test_missing_image_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.png"
            with self.assertRaises(FileNotFoundError):
                ImageSample.load(path)


if __name__ == "__main__":
    unittest.main()
