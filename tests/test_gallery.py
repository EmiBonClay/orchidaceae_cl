import unittest

import numpy as np

from app.gallery import THUMBNAIL_MAX_SIDE, fit_square_canvas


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


if __name__ == "__main__":
    unittest.main()
