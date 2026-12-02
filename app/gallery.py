import math
from pathlib import Path
from numbers import Integral
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from app import ImageSample


IMAGE_ROOT = Path(__file__).resolve().parents[1] / "images"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
THUMBNAIL_MAX_SIDE = 640
COLOR_ANALYSIS_MAX_SIDE = 128
COLOR_COMPARISON_ANALYSIS_MAX_SIDE = 48
GALLERY_PAGE_SIZES = [4, 8, 12]


@st.cache_data(show_spinner=False)
def discover_images(root: str) -> Dict[str, List[str]]:
    """Return image paths grouped by their immediate class-folder name."""
    image_root = Path(root).expanduser()
    if not image_root.is_dir():
        return {}

    images_by_class = {}
    class_folders = sorted(
        (path for path in image_root.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    for folder in class_folders:
        image_paths = sorted(
            (
                str(path)
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            ),
            key=lambda path: Path(path).name.casefold(),
        )
        if image_paths:
            images_by_class[folder.name] = image_paths
    return images_by_class


def interleave_class_images(
    images_by_class: Dict[str, List[str]], classes: List[str]
) -> List[Tuple[str, str]]:
    image_count = max((len(images_by_class[label]) for label in classes), default=0)
    return [
        (label, images_by_class[label][index])
        for index in range(image_count)
        for label in classes
        if index < len(images_by_class[label])
    ]


@st.cache_data(max_entries=48, show_spinner=False)
def load_gallery_image(path: str, label: str):
    """Load a preview, its six-color quantization, and its displayed palette."""
    image = ImageSample.load(path, label=label)
    thumbnail = make_thumbnail(image)
    quantized = thumbnail.quantize_colors(
        clusters=6,
        max_side=THUMBNAIL_MAX_SIDE,
        analysis_max_side=COLOR_ANALYSIS_MAX_SIDE,
    )
    colors, counts = np.unique(
        quantized.pixels.reshape(-1, 3), axis=0, return_counts=True
    )
    order = np.argsort(-counts, kind="stable")
    percentages = (counts[order] * (100.0 / counts.sum())).astype(np.float32)
    return (
        fit_square_canvas(thumbnail.pixels),
        fit_square_canvas(quantized.pixels),
        colors[order],
        percentages,
    )


@st.cache_data(max_entries=2048, show_spinner=False)
def load_palette_data(
    path: str,
    label: str,
    rgb_ranges: Optional[Tuple[Tuple[int, int], ...]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load only the dominant colors and pixel shares for an image."""
    pixels = load_color_analysis_pixels(path, label)
    if rgb_ranges is None:
        return ImageSample(pixels).dominant_colors(
            clusters=6,
            max_side=COLOR_COMPARISON_ANALYSIS_MAX_SIDE,
        )

    _, mask = apply_rgb_filter(pixels, rgb_ranges)
    return dominant_colors_for_mask(pixels, mask)


@st.cache_data(max_entries=2048, show_spinner=False)
def load_color_analysis_pixels(path: str, label: str) -> np.ndarray:
    """Load a small cached RGB sample for fast palette comparisons."""
    image = ImageSample.load(path, label=label)
    return resize_to_max_side(
        image, COLOR_COMPARISON_ANALYSIS_MAX_SIDE
    ).pixels


@st.cache_data(max_entries=48, show_spinner=False)
def load_canny_edges(path: str, label: str, lower_threshold: int, upper_threshold: int):
    """Load and cache the Canny edge map for a gallery thumbnail."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    return fit_square_canvas(
        image.canny_edges(lower_threshold, upper_threshold).pixels,
        background=255,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_dog_edges(path: str, label: str, threshold: int):
    """Load and cache the Difference of Gaussians map for a thumbnail."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    return fit_square_canvas(
        image.difference_of_gaussians(threshold=threshold).pixels,
        background=255,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_filtered_gallery_image(
    path: str,
    label: str,
    rgb_ranges: Tuple[Tuple[int, int], ...],
):
    """Load a K-means preview and palette using only matching RGB pixels."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    masked_pixels, mask = apply_rgb_filter(image.pixels, rgb_ranges)
    analysis_pixels = load_color_analysis_pixels(path, label)
    _, analysis_mask = apply_rgb_filter(analysis_pixels, rgb_ranges)
    colors, percentages = dominant_colors_for_mask(
        analysis_pixels, analysis_mask
    )
    quantized = quantize_matching_pixels(image.pixels, mask, colors)
    return (
        fit_square_canvas(masked_pixels),
        fit_square_canvas(quantized),
        colors,
        percentages,
    )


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


def dominant_colors_for_mask(
    pixels: np.ndarray, mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    if pixels.ndim != 3 or pixels.shape[2] != 3 or mask.shape != pixels.shape[:2]:
        raise ValueError("mask must match the RGB image dimensions")
    selected_pixels = pixels[mask]
    if selected_pixels.size == 0:
        raise ValueError("RGB filter matched no pixels in this image")

    selected_image = ImageSample(selected_pixels.reshape(1, -1, 3))
    return selected_image.dominant_colors(
        clusters=6,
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
        raise ValueError("RGB filter matched no pixels in this image")

    centers = colors.astype(np.float32)
    distances = (
        np.sum(selected_pixels * selected_pixels, axis=1, keepdims=True)
        - 2.0 * np.matmul(selected_pixels, centers.T)
        + np.sum(centers * centers, axis=1)
    )
    quantized = np.full_like(pixels, background)
    quantized[mask] = colors[np.argmin(distances, axis=1)]
    return quantized


def create_palette_strip(colors: np.ndarray) -> np.ndarray:
    strip = np.empty((24, len(colors) * 40, 3), dtype=np.uint8)
    for index, color in enumerate(colors):
        strip[:, index * 40 : (index + 1) * 40] = color
    return strip


def create_palette_composition(
    colors: np.ndarray,
    percentages: np.ndarray,
    width: int = 960,
    height: int = 36,
) -> np.ndarray:
    if colors.ndim != 2 or colors.shape[1] != 3 or len(colors) == 0:
        raise ValueError("colors must be a non-empty array of RGB colors")
    if percentages.ndim != 1 or len(percentages) != len(colors):
        raise ValueError("percentages must contain one value per color")
    if (
        not np.isfinite(percentages).all()
        or np.any(percentages < 0)
        or percentages.sum() <= 0
    ):
        raise ValueError("percentages must be finite, non-negative, and non-zero")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    boundaries = np.rint(np.cumsum(percentages) / percentages.sum() * width).astype(
        int
    )
    strip = np.empty((height, width, 3), dtype=np.uint8)
    start = 0
    for color, end in zip(colors, boundaries):
        strip[:, start:end] = color
        start = end
    return strip


def create_palette_wall(
    palettes: List[Tuple[str, str, np.ndarray, np.ndarray]],
    width: int = 1200,
    label_width: int = 400,
    row_height: int = 22,
) -> np.ndarray:
    if width <= label_width or label_width <= 0 or row_height < 6:
        raise ValueError("palette wall dimensions are too small")

    species_groups = []
    for species, _, _, _ in palettes:
        if not species_groups or species_groups[-1] != species:
            species_groups.append(species)
    wall = np.full(
        ((len(palettes) + len(species_groups)) * row_height, width, 3),
        28,
        dtype=np.uint8,
    )
    bar_width = width - label_width
    bar_height = row_height - 4
    row_index = 0
    current_species = None
    for species, observation, colors, percentages in palettes:
        if species != current_species:
            top = row_index * row_height
            wall[top : top + row_height] = (48, 48, 48)
            cv2.putText(
                wall[top : top + row_height, :label_width],
                species,
                (8, row_height - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            current_species = species
            row_index += 1

        top = row_index * row_height
        cv2.putText(
            wall[top : top + row_height, :label_width],
            observation,
            (8, row_height - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        wall[top + 2 : top + row_height - 2, label_width:] = (
            create_palette_composition(
                colors,
                percentages,
                width=bar_width,
                height=bar_height,
            )
        )
        row_index += 1
    return wall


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


def main() -> None:
    st.set_page_config(page_title="Orchidaceae Chile image gallery", layout="wide")
    st.title("Orchidaceae Chile image gallery")
    st.caption("Browse the local image collection by species.")

    with st.sidebar:
        st.header("Browse")
        root_text = st.text_input(
            "Image folder", value=str(IMAGE_ROOT), key="gallery_root"
        )
        image_root = Path(root_text).expanduser()
        if not image_root.is_dir():
            st.error("This image folder does not exist.")
            st.stop()

        images_by_class = discover_images(str(image_root))
        if not images_by_class:
            st.warning("No images were found inside class subfolders.")
            st.stop()

        species = st.selectbox(
            "Species",
            list(images_by_class),
            key="gallery_species",
        )
        search = (
            st.text_input("Search filenames", key="gallery_search")
            .strip()
            .casefold()
        )
        page_size = st.selectbox(
            "Images per page",
            GALLERY_PAGE_SIZES,
            index=0,
            key="gallery_page_size",
        )
        edge_method = st.selectbox(
            "Edge detection",
            [
                "None",
                "Canny",
                "Difference of Gaussians (DoG)",
                "Compare both",
            ],
            index=3,
            key="gallery_edge_method",
        )
        show_canny_edges = edge_method in ("Canny", "Compare both")
        show_dog_edges = edge_method in (
            "Difference of Gaussians (DoG)",
            "Compare both",
        )
        if show_canny_edges:
            lower_threshold, upper_threshold = st.slider(
                "Canny thresholds",
                min_value=0,
                max_value=255,
                value=(50, 150),
                help="Adjust the lower and upper thresholds used to detect edges.",
                key="gallery_canny_thresholds",
            )
        if show_dog_edges:
            dog_threshold = st.slider(
                "DoG threshold",
                min_value=0,
                max_value=64,
                value=8,
                help="Higher thresholds remove weaker Difference of Gaussians edges.",
                key="gallery_dog_threshold",
            )

    visible_images = [
        (species, path)
        for path in images_by_class[species]
        if search in Path(path).name.casefold()
    ]

    if not visible_images:
        st.info("No images match these filters.")
        return

    page_count = math.ceil(len(visible_images) / page_size)
    filter_state = (str(image_root.resolve()), species, search, page_size)
    if st.session_state.get("gallery_filter_state") != filter_state:
        st.session_state.gallery_filter_state = filter_state
        st.session_state.gallery_page = 1

    page = min(max(st.session_state.get("gallery_page", 1), 1), page_count)
    st.session_state.gallery_page = page

    st.metric("Images in {}".format(species), len(visible_images))

    previous, page_status, next_page = st.columns([1, 2, 1])
    with previous:
        if st.button(
            "Previous",
            disabled=page == 1,
            width="stretch",
            key="gallery_previous",
        ):
            st.session_state.gallery_page = page - 1
            st.rerun()
    with page_status:
        st.caption("Page {} of {}".format(page, page_count))
    with next_page:
        if st.button(
            "Next",
            disabled=page == page_count,
            width="stretch",
            key="gallery_next",
        ):
            st.session_state.gallery_page = page + 1
            st.rerun()

    start = (page - 1) * page_size
    page_images = visible_images[start : start + page_size]
    columns = st.columns(2)
    for index, (label, path) in enumerate(page_images):
        with columns[index % len(columns)]:
            try:
                filename = Path(path).stem
                label_prefix = label + "_"
                if filename.casefold().startswith(label_prefix.casefold()):
                    filename = filename[len(label_prefix) :]
                thumbnail, quantized, colors, percentages = load_gallery_image(
                    path, label
                )
                st.image(
                    thumbnail,
                    caption="{} | {}".format(label, filename),
                    width="stretch",
                )
                st.image(
                    quantized,
                    caption="K-means color zones (6 colors)",
                    width="stretch",
                )
                if show_canny_edges and show_dog_edges:
                    edge_columns = st.columns(2)
                    with edge_columns[0]:
                        st.image(
                            load_canny_edges(
                                path, label, lower_threshold, upper_threshold
                            ),
                            caption="Canny",
                            width="stretch",
                        )
                    with edge_columns[1]:
                        dog_edges = load_dog_edges(path, label, dog_threshold)
                        st.image(
                            overlay_dog_edges_on_colors(quantized, dog_edges),
                            caption="DoG edges on K-means colors",
                            width="stretch",
                        )
                elif show_canny_edges:
                    st.image(
                        load_canny_edges(
                            path, label, lower_threshold, upper_threshold
                        ),
                        caption="Canny edges",
                        width="stretch",
                    )
                elif show_dog_edges:
                    dog_edges = load_dog_edges(path, label, dog_threshold)
                    st.image(
                        overlay_dog_edges_on_colors(quantized, dog_edges),
                        caption="DoG edges on K-means colors",
                        width="stretch",
                    )
                color_details = " | ".join(
                    "#{:02X}{:02X}{:02X}: {:.1f}%".format(
                        int(color[0]),
                        int(color[1]),
                        int(color[2]),
                        float(percentage),
                    )
                    for color, percentage in zip(colors, percentages)
                )
                st.image(
                    create_palette_strip(colors),
                    caption="Dominant RGB colors, left to right: {}".format(
                        color_details
                    ),
                    width="stretch",
                )
            except (OSError, ValueError) as error:
                st.warning("Could not load {}: {}".format(Path(path).name, error))


if __name__ == "__main__":
    main()
