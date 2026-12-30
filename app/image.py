import math
from numbers import Integral, Real
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class ImageSample:
    """An RGB or grayscale image and its optional class label."""

    def __init__(
        self,
        pixels: np.ndarray,
        label: Optional[str] = None,
        source: Optional[Union[str, Path]] = None,
    ) -> None:
        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")
        if pixels.dtype != np.uint8:
            raise TypeError("pixels must have dtype uint8")
        if pixels.ndim not in (2, 3) or pixels.shape[0] == 0 or pixels.shape[1] == 0:
            raise ValueError("pixels must be a non-empty 2D or 3D image")
        if pixels.ndim == 3 and pixels.shape[2] not in (1, 3):
            raise ValueError("color images must have one or three channels")
        if label is not None and not isinstance(label, str):
            raise TypeError("label must be a string or None")

        self._pixels = np.array(pixels, copy=True, order="C")
        self.label = label
        self.source = Path(source) if source is not None else None

    @classmethod
    def load(
        cls, path: Union[str, Path], label: Optional[str] = None
    ) -> "ImageSample":
        """Load an image from disk and convert its color channels to RGB."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError("Image file does not exist: {}".format(source))

        bgr_pixels = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if bgr_pixels is None:
            raise ValueError("Unable to decode image file: {}".format(source))

        rgb_pixels = cv2.cvtColor(bgr_pixels, cv2.COLOR_BGR2RGB)
        return cls(rgb_pixels, label=label, source=source)

    @property
    def pixels(self) -> np.ndarray:
        """Return a copy of the image pixels in RGB or grayscale format."""
        return self._pixels.copy()

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._pixels.shape

    @property
    def width(self) -> int:
        return self._pixels.shape[1]

    @property
    def height(self) -> int:
        return self._pixels.shape[0]

    def resize(self, size: Tuple[int, int]) -> "ImageSample":
        """Return a resized copy; size is specified as (width, height)."""
        if (
            len(size) != 2
            or any(not isinstance(value, Integral) or value <= 0 for value in size)
        ):
            raise ValueError("size must contain two positive integers")

        pixels = cv2.resize(
            self._pixels,
            (int(size[0]), int(size[1])),
            interpolation=cv2.INTER_AREA,
        )
        return ImageSample(pixels, label=self.label, source=self.source)

    def grayscale(self) -> "ImageSample":
        """Return a grayscale copy of the image."""
        if self._pixels.ndim == 2:
            pixels = self._pixels
        elif self._pixels.shape[2] == 1:
            pixels = self._pixels[:, :, 0]
        else:
            pixels = cv2.cvtColor(self._pixels, cv2.COLOR_RGB2GRAY)

        return ImageSample(pixels, label=self.label, source=self.source)

    def dominant_colors(
        self, clusters: int = 6, max_side: int = 128
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return RGB cluster centers and their percentage of image pixels."""
        if not isinstance(clusters, Integral) or isinstance(clusters, bool) or clusters < 1:
            raise ValueError("clusters must be a positive integer")
        if not isinstance(max_side, Integral) or isinstance(max_side, bool) or max_side < 1:
            raise ValueError("max_side must be a positive integer")
        if self._pixels.ndim != 3 or self._pixels.shape[2] != 3:
            raise ValueError("dominant color analysis requires an RGB image")

        image = self
        longest_side = max(self.width, self.height)
        if longest_side > max_side:
            scale = max_side / float(longest_side)
            size = (
                max(1, round(self.width * scale)),
                max(1, round(self.height * scale)),
            )
            image = self.resize(size)

        pixels = np.ascontiguousarray(image._pixels.reshape(-1, 3), dtype=np.float32)
        unique_count = np.unique(pixels, axis=0).shape[0]
        cluster_count = min(int(clusters), unique_count)

        if cluster_count == 1:
            colors = np.rint(pixels[0]).astype(np.uint8).reshape(1, 3)
            return colors, np.array([100.0], dtype=np.float32)

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.2,
        )
        _, labels, centers = cv2.kmeans(
            pixels,
            cluster_count,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )
        counts = np.bincount(labels.reshape(-1), minlength=cluster_count)
        order = np.argsort(-counts, kind="stable")
        order = order[counts[order] > 0]

        colors = np.rint(np.clip(centers[order], 0, 255)).astype(np.uint8)
        percentages = (counts[order] * (100.0 / pixels.shape[0])).astype(np.float32)
        return colors, percentages

    def quantize_colors(
        self, clusters: int = 6, max_side: int = 640, analysis_max_side: int = 128
    ) -> "ImageSample":
        """Return a resized image represented by its nearest K-means colors."""
        if self._pixels.ndim != 3 or self._pixels.shape[2] != 3:
            raise ValueError("color quantization requires an RGB image")
        if (
            not isinstance(max_side, Integral)
            or isinstance(max_side, bool)
            or max_side < 1
        ):
            raise ValueError("max_side must be a positive integer")

        image = self
        longest_side = max(self.width, self.height)
        if longest_side > max_side:
            scale = max_side / float(longest_side)
            size = (
                max(1, round(self.width * scale)),
                max(1, round(self.height * scale)),
            )
            image = self.resize(size)

        colors, _ = image.dominant_colors(
            clusters=clusters, max_side=analysis_max_side
        )
        centers = colors.astype(np.float32)
        pixels = np.ascontiguousarray(image._pixels.reshape(-1, 3), dtype=np.float32)
        distances = (
            np.sum(pixels * pixels, axis=1, keepdims=True)
            - 2.0 * np.matmul(pixels, centers.T)
            + np.sum(centers * centers, axis=1)
        )
        nearest_centers = np.argmin(distances, axis=1)
        quantized_pixels = colors[nearest_centers].reshape(image._pixels.shape)
        return ImageSample(
            quantized_pixels,
            label=self.label,
            source=self.source,
        )

    def canny_edges(
        self, lower_threshold: int = 50, upper_threshold: int = 150
    ) -> "ImageSample":
        """Return a light-background grayscale image with dark Canny edges."""
        for name, threshold in (
            ("lower_threshold", lower_threshold),
            ("upper_threshold", upper_threshold),
        ):
            if (
                not isinstance(threshold, Integral)
                or isinstance(threshold, bool)
                or not 0 <= threshold <= 255
            ):
                raise ValueError("{} must be an integer from 0 to 255".format(name))
        if lower_threshold > upper_threshold:
            raise ValueError("lower_threshold must not exceed upper_threshold")

        grayscale = self.grayscale()._pixels
        blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
        edges = cv2.Canny(blurred, int(lower_threshold), int(upper_threshold))
        inverted_edges = cv2.bitwise_not(edges)
        return ImageSample(
            inverted_edges,
            label=self.label,
            source=self.source,
        )

    def difference_of_gaussians(
        self,
        sigma_small: float = 1.0,
        sigma_large: float = 2.0,
        threshold: int = 8,
    ) -> "ImageSample":
        """Return a light-background map with dark Difference of Gaussians edges."""
        for name, sigma in (("sigma_small", sigma_small), ("sigma_large", sigma_large)):
            if (
                not isinstance(sigma, Real)
                or isinstance(sigma, bool)
                or not math.isfinite(float(sigma))
                or sigma <= 0
            ):
                raise ValueError("{} must be a positive finite number".format(name))
        if sigma_small >= sigma_large:
            raise ValueError("sigma_small must be less than sigma_large")
        if (
            not isinstance(threshold, Integral)
            or isinstance(threshold, bool)
            or not 0 <= threshold <= 255
        ):
            raise ValueError("threshold must be an integer from 0 to 255")

        grayscale = self.grayscale()._pixels
        blurred_small = cv2.GaussianBlur(
            grayscale, (0, 0), sigmaX=float(sigma_small)
        )
        blurred_large = cv2.GaussianBlur(
            grayscale, (0, 0), sigmaX=float(sigma_large)
        )
        difference = cv2.absdiff(blurred_small, blurred_large)
        _, edges = cv2.threshold(
            difference, int(threshold), 255, cv2.THRESH_BINARY
        )
        inverted_edges = cv2.bitwise_not(edges)
        return ImageSample(
            inverted_edges,
            label=self.label,
            source=self.source,
        )

    def laplacian_of_gaussian(
        self,
        sigma: float = 2.0,
        threshold: int = 2,
    ) -> "ImageSample":
        """Return a light-background map with dark Laplacian of Gaussian edges.

        Edges are the zero crossings of the Laplacian of the Gaussian-blurred
        grayscale image whose response changes by at least ``threshold``.
        """
        if (
            not isinstance(sigma, Real)
            or isinstance(sigma, bool)
            or not math.isfinite(float(sigma))
            or sigma <= 0
        ):
            raise ValueError("sigma must be a positive finite number")
        if (
            not isinstance(threshold, Integral)
            or isinstance(threshold, bool)
            or not 0 <= threshold <= 255
        ):
            raise ValueError("threshold must be an integer from 0 to 255")

        grayscale = self.grayscale()._pixels.astype(np.float32)
        blurred = cv2.GaussianBlur(grayscale, (0, 0), sigmaX=float(sigma))
        response = cv2.Laplacian(blurred, cv2.CV_32F)

        edges = np.zeros(response.shape, dtype=bool)
        for first, second, first_edges, second_edges in (
            (
                response[:, :-1],
                response[:, 1:],
                edges[:, :-1],
                edges[:, 1:],
            ),
            (
                response[:-1, :],
                response[1:, :],
                edges[:-1, :],
                edges[1:, :],
            ),
        ):
            crossing = (first * second < 0) & (
                np.abs(first - second) >= threshold
            )
            first_is_closer = np.abs(first) <= np.abs(second)
            first_edges |= crossing & first_is_closer
            second_edges |= crossing & ~first_is_closer

        inverted_edges = np.where(edges, 0, 255).astype(np.uint8)
        return ImageSample(
            inverted_edges,
            label=self.label,
            source=self.source,
        )

    def crop(self, box: Tuple[int, int, int, int]) -> "ImageSample":
        """Return a cropped copy for the (left, top, right, bottom) box."""
        if len(box) != 4 or any(not isinstance(value, Integral) for value in box):
            raise ValueError("box must contain four integer coordinates")

        left, top, right, bottom = (int(value) for value in box)
        if not (0 <= left < right <= self.width and 0 <= top < bottom <= self.height):
            raise ValueError("crop box must be non-empty and inside the image")

        pixels = self._pixels[top:bottom, left:right]
        return ImageSample(pixels, label=self.label, source=self.source)

    def to_feature_vector(self, normalize: bool = True) -> np.ndarray:
        """Flatten pixels into a float32 vector suitable for later classifiers."""
        vector = self._pixels.astype(np.float32).reshape(-1)
        if normalize:
            vector /= 255.0
        return vector

    def save(self, path: Union[str, Path]) -> Path:
        """Save the image, converting RGB pixels to the format expected by OpenCV."""
        destination = Path(path)
        pixels = self._pixels

        if pixels.ndim == 3:
            if pixels.shape[2] == 3:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            else:
                pixels = pixels[:, :, 0]

        success, encoded = cv2.imencode(destination.suffix, pixels)
        if not success:
            raise ValueError("Unsupported image format: {}".format(destination.suffix))
        encoded.tofile(str(destination))
        return destination
