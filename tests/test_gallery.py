import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from reportlab.pdfgen.canvas import Canvas

from app.gallery import (
    ColorZoneSettings,
    create_palette_composition,
    create_palette_wall,
    create_coloring_book_pdf,
    interleave_class_images,
    load_hsv_flower_canny_edges,
    pdf_image_reader,
)
from app.methods import (
    THUMBNAIL_MAX_SIDE,
    adjust_rgb_channels,
    apply_hsv_flower_filter,
    apply_rgb_filter,
    attenuate_blue_green,
    dominant_colors_for_mask,
    equalize_hsv_value,
    fit_square_canvas,
    overlay_dog_edges_on_colors,
    quantize_matching_pixels,
    quantize_gallery_pixels,
    six_hue_percentages,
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
        limited_colors, _ = dominant_colors_for_mask(pixels, mask, clusters=1)
        quantized = quantize_matching_pixels(pixels, mask, colors)

        np.testing.assert_array_equal(mask, [[True, False, True]])
        np.testing.assert_array_equal(masked[0, 1], [28, 28, 28])
        np.testing.assert_array_equal(quantized[0, 1], [28, 28, 28])
        self.assertAlmostEqual(float(percentages.sum()), 100.0)
        self.assertEqual(len(colors), 2)
        self.assertEqual(len(limited_colors), 1)

    def test_masked_dominant_colors_sample_large_images(self):
        pixels = np.empty((256, 256, 3), dtype=np.uint8)
        pixels[:, :128] = [10, 20, 30]
        pixels[:, 128:] = [200, 210, 220]
        mask = np.ones(pixels.shape[:2], dtype=bool)

        colors, percentages = dominant_colors_for_mask(pixels, mask, clusters=2)

        self.assertEqual(
            {tuple(color) for color in colors},
            {(10, 20, 30), (200, 210, 220)},
        )
        np.testing.assert_allclose(percentages, [50.0, 50.0])

    def test_matching_pixel_quantization_handles_multiple_chunks(self):
        pixels = np.empty((160, 256, 3), dtype=np.uint8)
        pixels[:, :128] = [10, 20, 30]
        pixels[:, 128:] = [200, 210, 220]
        mask = np.ones(pixels.shape[:2], dtype=bool)
        colors = np.array([[10, 20, 30], [200, 210, 220]], dtype=np.uint8)

        quantized = quantize_matching_pixels(pixels, mask, colors)

        np.testing.assert_array_equal(quantized, pixels)

    def test_rgb_channel_offsets_clip_values_without_mutating_source(self):
        pixels = np.array([[[250, 10, 125]]], dtype=np.uint8)

        adjusted = adjust_rgb_channels(pixels, (20, -20, 0))

        np.testing.assert_array_equal(adjusted, [[[255, 0, 125]]])
        np.testing.assert_array_equal(pixels, [[[250, 10, 125]]])

    def test_six_hue_percentages_follow_requested_radial_order(self):
        hsv_pixels = np.array(
            [[[30, 255, 255], [0, 255, 255], [150, 255, 255],
              [120, 255, 255], [90, 255, 255], [60, 255, 255]]],
            dtype=np.uint8,
        )
        pixels = cv2.cvtColor(hsv_pixels, cv2.COLOR_HSV2RGB)

        percentages = six_hue_percentages(pixels)

        np.testing.assert_allclose(percentages, np.full(6, 100.0 / 6))

    def test_six_hue_percentages_exclude_grayscale_and_wrap_red_hue(self):
        hsv_pixels = np.array([[[179, 255, 255], [0, 0, 120]]], dtype=np.uint8)
        pixels = cv2.cvtColor(hsv_pixels, cv2.COLOR_HSV2RGB)

        percentages = six_hue_percentages(pixels)

        np.testing.assert_array_equal(percentages, [0, 50, 0, 0, 0, 0])

    def test_blue_green_attenuation_preserves_red_and_scales_other_channels(self):
        pixels = np.array([[[100, 200, 150]]], dtype=np.uint8)

        attenuated = attenuate_blue_green(pixels, 10)

        np.testing.assert_array_equal(attenuated, [[[100, 180, 135]]])
        np.testing.assert_array_equal(pixels, [[[100, 200, 150]]])

    def test_gallery_quantization_uses_requested_cluster_count(self):
        pixels = np.array(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]]],
            dtype=np.uint8,
        )

        _, four_colors, _ = quantize_gallery_pixels(pixels, clusters=4)
        _, two_colors, _ = quantize_gallery_pixels(pixels, clusters=2)

        self.assertEqual(len(four_colors), 4)
        self.assertEqual(len(two_colors), 2)

    def test_hsv_value_equalization_expands_gray_contrast(self):
        pixels = np.array(
            [[[32, 32, 32], [96, 96, 96], [160, 160, 160], [224, 224, 224]]],
            dtype=np.uint8,
        )
        original = pixels.copy()

        equalized = equalize_hsv_value(pixels)

        self.assertEqual(equalized.shape, pixels.shape)
        self.assertEqual(equalized.dtype, np.uint8)
        self.assertGreater(int(equalized.max()) - int(equalized.min()), 200)
        np.testing.assert_array_equal(pixels, original)

    def test_hsv_value_equalization_preserves_visible_pixel_hues(self):
        pixels = np.array(
            [[[255, 220, 0], [220, 150, 25], [180, 90, 30]]],
            dtype=np.uint8,
        )

        equalized = equalize_hsv_value(pixels)
        original_hues = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[:, :, 0]
        equalized_hsv = cv2.cvtColor(equalized, cv2.COLOR_RGB2HSV)
        visible = equalized_hsv[:, :, 2] > 0

        np.testing.assert_array_equal(
            equalized_hsv[:, :, 0][visible], original_hues[visible]
        )

    def test_hsv_flower_filter_keeps_bright_whites_and_yellows(self):
        pixels = np.array(
            [[[245, 245, 245], [255, 220, 0], [0, 255, 0], [0, 0, 255],
              [100, 100, 100]]],
            dtype=np.uint8,
        )

        filtered, mask = apply_hsv_flower_filter(
            pixels,
            yellow_hue_range=(18, 38),
            white_max_saturation=55,
            white_min_value=155,
            yellow_min_saturation=45,
            yellow_min_value=100,
        )

        np.testing.assert_array_equal(mask, [[True, True, False, False, False]])
        np.testing.assert_array_equal(filtered[0, 0], [245, 245, 245])
        np.testing.assert_array_equal(filtered[0, 1], [255, 220, 0])
        np.testing.assert_array_equal(filtered[0, 2:], [[28, 28, 28]] * 3)

    def test_hsv_filter_masks_dark_mid_gray_tones(self):
        hsv_pixels = np.array([[[26, 50, 120], [26, 100, 120]]], dtype=np.uint8)
        pixels = cv2.cvtColor(hsv_pixels, cv2.COLOR_HSV2RGB)
        filter_options = {
            "yellow_hue_range": (18, 38),
            "white_max_saturation": 0,
            "white_min_value": 255,
            "yellow_min_saturation": 45,
            "yellow_min_value": 100,
        }

        _, masked_gray = apply_hsv_flower_filter(pixels, **filter_options)
        _, unmasked_gray = apply_hsv_flower_filter(
            pixels, **filter_options, exclude_gray=False
        )

        np.testing.assert_array_equal(masked_gray, [[False, True]])
        np.testing.assert_array_equal(unmasked_gray, [[True, True]])

    def test_hsv_filter_can_equalize_only_selected_flower_pixels(self):
        pixels = np.array(
            [[[120, 104, 0], [160, 139, 0], [200, 174, 0], [0, 180, 0]]],
            dtype=np.uint8,
        )

        filtered, mask = apply_hsv_flower_filter(
            pixels,
            yellow_hue_range=(18, 38),
            white_max_saturation=0,
            white_min_value=255,
            yellow_min_saturation=45,
            yellow_min_value=100,
            equalize_selected_value=True,
        )
        equalized_hsv = cv2.cvtColor(filtered[:, :3], cv2.COLOR_RGB2HSV)

        np.testing.assert_array_equal(mask, [[True, True, True, False]])
        self.assertGreater(
            int(equalized_hsv[:, :, 2].max()) - int(equalized_hsv[:, :, 2].min()),
            200,
        )
        np.testing.assert_array_equal(filtered[0, 3], [28, 28, 28])

    def test_hsv_equalized_canny_edges_include_filtered_flower_boundaries(self):
        pixels = np.full((64, 64, 3), [64, 64, 64], dtype=np.uint8)
        pixels[16:48, 16:48] = [245, 245, 245]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flower.png"
            self.assertTrue(
                cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
            )
            edges = load_hsv_flower_canny_edges(
                str(path),
                "test",
                50,
                110,
                (18, 38),
                55,
                155,
                45,
                100,
            )

        self.assertEqual(edges.shape, (640, 640))
        self.assertTrue(np.any(edges < 255))

    def test_coloring_book_pdf_has_one_page_per_observation(self):
        observations = []
        with tempfile.TemporaryDirectory() as directory:
            for index in range(2):
                pixels = np.full((64, 64, 3), [64, 64, 64], dtype=np.uint8)
                pixels[16:48, 16:48] = [245, 245, 245]
                path = Path(directory) / "Gavilea_test_{}.png".format(index)
                self.assertTrue(
                    cv2.imwrite(
                        str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                    )
                )
                observations.append(("Gavilea_test", str(path)))

            settings = ColorZoneSettings(
                method="Standard K-means",
                clusters=4,
                attenuation_percent=12,
                yellow_hue_range=(18, 38),
                white_max_saturation=55,
                white_min_value=155,
                yellow_min_saturation=45,
                yellow_min_value=100,
                exclude_gray=True,
                gray_max_saturation=55,
                gray_max_value=154,
            )
            embedded_images = []
            image_reader = pdf_image_reader

            def capture_pdf_image(pixels):
                embedded_images.append(pixels.copy())
                return image_reader(pixels)

            image_positions = []
            draw_image = Canvas.drawImage

            def capture_image_position(pdf_canvas, image, x, y, *args, **kwargs):
                image_positions.append((x, y))
                return draw_image(pdf_canvas, image, x, y, *args, **kwargs)

            with patch(
                "app.gallery.pdf_image_reader", side_effect=capture_pdf_image
            ), patch(
                "app.gallery.canvas.Canvas.drawImage",
                new=capture_image_position,
            ):
                pdf_data = create_coloring_book_pdf(
                    observations, "None", 50, 110, settings
                )

        self.assertTrue(pdf_data.startswith(b"%PDF-"))
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", pdf_data)), 2)
        self.assertEqual(
            sum(np.array_equal(image, pixels) for image in embedded_images),
            len(observations),
        )
        self.assertEqual(len(image_positions), 4 * len(observations))
        for offset in range(0, len(image_positions), 4):
            _, original_position = image_positions[offset : offset + 2]
            color_guide_position = image_positions[offset + 2]
            self.assertLess(original_position[0], color_guide_position[0])
            self.assertLess(original_position[1], color_guide_position[1])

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
