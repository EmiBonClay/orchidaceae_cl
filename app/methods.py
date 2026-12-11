from numbers import Integral
from typing import Dict, Tuple

import cv2
import numpy as np

from app import ImageSample


THUMBNAIL_MAX_SIDE = 640
COLOR_ANALYSIS_MAX_SIDE = 128


def make_thumbnail(image: ImageSample) -> ImageSample:
    return resize_to_max_side(image, THUMBNAIL_MAX_SIDE)


def resize_to_max_side(image: ImageSample, max_side: int) -> ImageSample:
    if not isinstance(max_side, Integral) or isinstance(max_side, bool) or max_side < 1:
        raise ValueError("max_side must be a positive integer")
    longest_side = max(image.width, image.height)
    if longest_side <= max_side:
        return image

    scale = max_side / float(longest_side)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size)


def fit_square_canvas(pixels: np.ndarray, background: int = 28) -> np.ndarray:
    """Fit an image into a fixed square without changing its aspect ratio."""
    height, width = pixels.shape[:2]
    scale = THUMBNAIL_MAX_SIDE / float(max(height, width))
    size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(pixels, size, interpolation=interpolation)

    if pixels.ndim == 2:
        canvas = np.full(
            (THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE),
            background,
            dtype=pixels.dtype,
        )
    else:
        canvas = np.full(
            (THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE, pixels.shape[2]),
            background,
            dtype=pixels.dtype,
        )

    top = (THUMBNAIL_MAX_SIDE - resized.shape[0]) // 2
    left = (THUMBNAIL_MAX_SIDE - resized.shape[1]) // 2
    canvas[
        top : top + resized.shape[0],
        left : left + resized.shape[1],
    ] = resized
    return canvas


def quantize_gallery_pixels(
    pixels: np.ndarray,
    clusters: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    quantized = ImageSample(pixels).quantize_colors(
        clusters=clusters,
        max_side=THUMBNAIL_MAX_SIDE,
        analysis_max_side=COLOR_ANALYSIS_MAX_SIDE,
    )
    colors, counts = np.unique(
        quantized.pixels.reshape(-1, 3), axis=0, return_counts=True
    )
    order = np.argsort(-counts, kind="stable")
    percentages = (counts[order] * (100.0 / counts.sum())).astype(np.float32)
    return quantized.pixels, colors[order], percentages


def apply_rgb_filter(
    pixels: np.ndarray,
    rgb_ranges: Tuple[Tuple[int, int], ...],
    background: int = 28,
) -> Tuple[np.ndarray, np.ndarray]:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
    ):
        raise ValueError("pixels must be an RGB uint8 image")
    if len(rgb_ranges) != 3:
        raise ValueError("rgb_ranges must contain R, G, and B ranges")
    if (
        not isinstance(background, Integral)
        or isinstance(background, bool)
        or not 0 <= background <= 255
    ):
        raise ValueError("background must be an integer from 0 to 255")

    mask = np.ones(pixels.shape[:2], dtype=bool)
    for channel, bounds in enumerate(rgb_ranges):
        if (
            len(bounds) != 2
            or any(
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or not 0 <= value <= 255
                for value in bounds
            )
        ):
            raise ValueError("each RGB range must contain two values from 0 to 255")
        lower, upper = bounds
        if lower > upper:
            raise ValueError("RGB range minimum must not exceed its maximum")
        mask &= (pixels[:, :, channel] >= lower) & (pixels[:, :, channel] <= upper)

    filtered = np.full_like(pixels, int(background))
    filtered[mask] = pixels[mask]
    return filtered, mask


def adjust_rgb_channels(
    pixels: np.ndarray, offsets: Tuple[int, int, int]
) -> np.ndarray:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
    ):
        raise ValueError("pixels must be an RGB uint8 image")
    if len(offsets) != 3 or any(
        not isinstance(offset, Integral)
        or isinstance(offset, bool)
        or not -255 <= offset <= 255
        for offset in offsets
    ):
        raise ValueError("offsets must contain three integers from -255 to 255")

    adjusted = pixels.astype(np.int16) + np.asarray(offsets, dtype=np.int16)
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def six_hue_percentages(
    pixels: np.ndarray, min_saturation: int = 40
) -> np.ndarray:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or pixels.shape[0] == 0
        or pixels.shape[1] == 0
    ):
        raise ValueError("pixels must be a non-empty RGB uint8 image")
    if (
        not isinstance(min_saturation, Integral)
        or isinstance(min_saturation, bool)
        or not 0 <= min_saturation <= 255
    ):
        raise ValueError("min_saturation must be an integer from 0 to 255")

    hsv_pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    chromatic_mask = hsv_pixels[:, :, 1] >= min_saturation
    if not chromatic_mask.any():
        return np.zeros(6, dtype=np.float32)

    hue_centers = np.array([30, 0, 150, 120, 90, 60], dtype=np.int16)
    hue_values = hsv_pixels[:, :, 0].astype(np.int16)
    hue_distance = np.abs(hue_values[:, :, np.newaxis] - hue_centers)
    hue_distance = np.minimum(hue_distance, 180 - hue_distance)
    hue_groups = np.argmin(hue_distance, axis=2)
    counts = np.bincount(hue_groups[chromatic_mask], minlength=6)
    return (counts * (100.0 / pixels.shape[0] / pixels.shape[1])).astype(
        np.float32
    )


def rgb_histograms(
    pixels: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or pixels.shape[0] == 0
        or pixels.shape[1] == 0
    ):
        raise ValueError("pixels must be a non-empty RGB uint8 image")

    channel_histograms = {
        name: np.bincount(
            pixels[:, :, index].ravel().astype(np.intp, copy=False),
            minlength=256,
        )
        for index, name in enumerate(("Red", "Green", "Blue"))
    }
    combined_histogram = np.bincount(
        pixels.reshape(-1).astype(np.intp, copy=False),
        minlength=256,
    )
    return channel_histograms, combined_histogram


def attenuate_blue_green(
    pixels: np.ndarray, attenuation_percent: int
) -> np.ndarray:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
    ):
        raise ValueError("pixels must be an RGB uint8 image")
    if (
        not isinstance(attenuation_percent, Integral)
        or isinstance(attenuation_percent, bool)
        or not 0 <= attenuation_percent <= 100
    ):
        raise ValueError("attenuation_percent must be an integer from 0 to 100")

    attenuated = pixels.copy()
    channel_scale = 1.0 - attenuation_percent / 100.0
    attenuated[:, :, 1:] = np.rint(
        attenuated[:, :, 1:].astype(np.float32) * channel_scale
    ).astype(np.uint8)
    return attenuated


def equalize_hsv_value(pixels: np.ndarray) -> np.ndarray:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
    ):
        raise ValueError("pixels must be an RGB uint8 image")

    hsv_pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    hsv_pixels[:, :, 2] = cv2.equalizeHist(hsv_pixels[:, :, 2])
    return cv2.cvtColor(hsv_pixels, cv2.COLOR_HSV2RGB)


def apply_hsv_flower_filter(
    pixels: np.ndarray,
    yellow_hue_range: Tuple[int, int],
    white_max_saturation: int,
    white_min_value: int,
    yellow_min_saturation: int,
    yellow_min_value: int,
    background: int = 28,
    equalize_selected_value: bool = False,
    exclude_gray: bool = True,
    gray_max_saturation: int = 55,
    gray_max_value: int = 154,
) -> Tuple[np.ndarray, np.ndarray]:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
    ):
        raise ValueError("pixels must be an RGB uint8 image")
    if (
        len(yellow_hue_range) != 2
        or any(
            not isinstance(value, Integral)
            or isinstance(value, bool)
            or not 0 <= value <= 179
            for value in yellow_hue_range
        )
    ):
        raise ValueError("yellow_hue_range must contain two values from 0 to 179")
    hue_min, hue_max = yellow_hue_range
    if hue_min > hue_max:
        raise ValueError("yellow hue minimum must not exceed its maximum")
    thresholds = (
        white_max_saturation,
        white_min_value,
        yellow_min_saturation,
        yellow_min_value,
        background,
        gray_max_saturation,
        gray_max_value,
    )
    if any(
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or not 0 <= value <= 255
        for value in thresholds
    ):
        raise ValueError("HSV thresholds and background must be integers from 0 to 255")
    if not isinstance(equalize_selected_value, bool):
        raise ValueError("equalize_selected_value must be a boolean")
    if not isinstance(exclude_gray, bool):
        raise ValueError("exclude_gray must be a boolean")

    hsv_pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    saturation = hsv_pixels[:, :, 1]
    value = hsv_pixels[:, :, 2]
    white_mask = (saturation <= white_max_saturation) & (value >= white_min_value)
    yellow_mask = (
        (hsv_pixels[:, :, 0] >= hue_min)
        & (hsv_pixels[:, :, 0] <= hue_max)
        & (saturation >= yellow_min_saturation)
        & (value >= yellow_min_value)
    )
    mask = white_mask | yellow_mask
    if exclude_gray:
        gray_mask = (saturation <= gray_max_saturation) & (value <= gray_max_value)
        mask &= ~gray_mask
    filtered = np.full_like(pixels, int(background))
    if equalize_selected_value and mask.any():
        selected_pixels = pixels[mask].reshape(1, -1, 3)
        filtered[mask] = equalize_hsv_value(selected_pixels).reshape(-1, 3)
    else:
        filtered[mask] = pixels[mask]
    return filtered, mask


def dominant_colors_for_mask(
    pixels: np.ndarray, mask: np.ndarray, clusters: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    if pixels.ndim != 3 or pixels.shape[2] != 3 or mask.shape != pixels.shape[:2]:
        raise ValueError("mask must match the RGB image dimensions")
    selected_pixels = pixels[mask]
    if selected_pixels.size == 0:
        raise ValueError("filter matched no pixels in this image")

    selected_image = ImageSample(selected_pixels.reshape(1, -1, 3))
    return selected_image.dominant_colors(
        clusters=clusters,
        max_side=max(1, selected_pixels.shape[0]),
    )


def quantize_matching_pixels(
    pixels: np.ndarray,
    mask: np.ndarray,
    colors: np.ndarray,
    background: int = 28,
) -> np.ndarray:
    if pixels.ndim != 3 or pixels.shape[2] != 3 or mask.shape != pixels.shape[:2]:
        raise ValueError("mask must match the RGB image dimensions")
    if colors.ndim != 2 or colors.shape[1] != 3 or len(colors) == 0:
        raise ValueError("colors must be a non-empty array of RGB colors")

    selected_pixels = pixels[mask].astype(np.float32)
    if selected_pixels.size == 0:
        raise ValueError("filter matched no pixels in this image")

    centers = colors.astype(np.float32)
    distances = (
        np.sum(selected_pixels * selected_pixels, axis=1, keepdims=True)
        - 2.0 * np.matmul(selected_pixels, centers.T)
        + np.sum(centers * centers, axis=1)
    )
    quantized = np.full_like(pixels, background)
    quantized[mask] = colors[np.argmin(distances, axis=1)]
    return quantized


def overlay_dog_edges_on_colors(
    color_zones: np.ndarray, inverted_edges: np.ndarray
) -> np.ndarray:
    if color_zones.ndim != 3 or color_zones.shape[2] != 3:
        raise ValueError("color_zones must be an RGB image")
    if inverted_edges.shape != color_zones.shape[:2]:
        raise ValueError("inverted_edges must match the color image dimensions")

    overlay = color_zones.copy()
    overlay[inverted_edges == 0] = (0, 0, 0)
    return overlay
