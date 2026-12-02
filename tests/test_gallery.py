import unittest

import numpy as np

from app.gallery import (
    THUMBNAIL_MAX_SIDE,
    apply_rgb_filter,
    create_palette_composition,
    create_palette_wall,
    dominant_colors_for_mask,
    fit_square_canvas,
    interleave_class_images,
    overlay_dog_edges_on_colors,
    quantize_matching_pixels,
)


class GalleryLayoutTests(unittest.TestCase):
    def test_square_canvas_keeps_image_aspect_ratio_and_uniform_size(self):
        portrait = np.full((640, 320, 3), [100, 150, 200], dtype=np.uint8)
        landscape = np.full((320, 640, 3), [40, 80, 120], dtype=np.uint8)

        portrait_canvas = fit_square_canvas(portrait)
        landscape_canvas = fit_square_canvas(landscape)

        expected_shape = (THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE, 3)
        self.assertEqual(portrait_canvas.shape, expected_shape)
        self.assertEqual(landscape_canvas.shape, expected_shape)
        np.testing.assert_array_equal(portrait_canvas[0, 0], [28, 28, 28])
        np.testing.assert_array_equal(portrait_canvas[0, 160], [100, 150, 200])
        np.testing.assert_array_equal(landscape_canvas[0, 0], [28, 28, 28])
        np.testing.assert_array_equal(landscape_canvas[160, 0], [40, 80, 120])

    def test_dog_edges_overlay_on_kmeans_colors(self):
        colors = np.full((2, 2, 3), [20, 100, 180], dtype=np.uint8)
        inverted_edges = np.full((2, 2), 255, dtype=np.uint8)
        inverted_edges[0, 0] = 0

        overlay = overlay_dog_edges_on_colors(colors, inverted_edges)

        np.testing.assert_array_equal(overlay[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(overlay[1, 1], [20, 100, 180])

    def test_palette_composition_width_matches_color_share(self):
        colors = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
        percentages = np.array([75.0, 25.0], dtype=np.float32)

        strip = create_palette_composition(colors, percentages, width=8, height=2)

        self.assertEqual(strip.shape, (2, 8, 3))
        self.assertTrue(np.all(strip[:, :6] == [255, 0, 0]))
        self.assertTrue(np.all(strip[:, 6:] == [0, 0, 255]))

    def test_palette_wall_contains_labeled_rows_without_hex_text(self):
        red_blue = (
            "Gavilea_a",
            "observation-1",
            np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8),
            np.array([50.0, 50.0], dtype=np.float32),
        )
        green = (
            "Gavilea_b",
            "observation-2",
            np.array([[0, 255, 0]], dtype=np.uint8),
            np.array([100.0], dtype=np.float32),
        )

        wall = create_palette_wall(
            [red_blue, green], width=320, label_width=260, row_height=20
        )

        self.assertEqual(wall.shape, (80, 320, 3))
        self.assertTrue(np.any(wall[:20, :260] != 48))
        self.assertTrue(np.any(wall[20:40, :260] != 28))
        self.assertTrue(np.any(wall[40:60, :260] != 48))
        self.assertTrue(np.any(wall[60:80, :260] != 28))
        self.assertTrue(np.all(wall[22:38, 260:290] == [255, 0, 0]))
        self.assertTrue(np.all(wall[22:38, 290:320] == [0, 0, 255]))
        self.assertTrue(np.all(wall[62:78, 260:320] == [0, 255, 0]))

    def test_rgb_filter_keeps_matching_pixels_for_palette_and_preview(self):
        pixels = np.array(
            [[[10, 200, 10], [200, 50, 10], [20, 100, 20]]],
            dtype=np.uint8,
        )
        ranges = ((0, 30), (90, 255), (0, 30))

        masked, mask = apply_rgb_filter(pixels, ranges)
        colors, percentages = dominant_colors_for_mask(pixels, mask)
        quantized = quantize_matching_pixels(pixels, mask, colors)

        np.testing.assert_array_equal(mask, [[True, False, True]])
        np.testing.assert_array_equal(masked[0, 1], [28, 28, 28])
        np.testing.assert_array_equal(quantized[0, 1], [28, 28, 28])
        self.assertAlmostEqual(float(percentages.sum()), 100.0)
        self.assertEqual(len(colors), 2)

    def test_class_images_are_interleaved_for_cross_species_comparison(self):
        images = {
            "Gavilea_a": ["a1", "a2"],
            "Gavilea_b": ["b1"],
            "Gavilea_c": ["c1", "c2"],
        }

        observations = interleave_class_images(images, list(images))

        self.assertEqual(
            observations,
            [
                ("Gavilea_a", "a1"),
                ("Gavilea_b", "b1"),
                ("Gavilea_c", "c1"),
                ("Gavilea_a", "a2"),
                ("Gavilea_c", "c2"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
