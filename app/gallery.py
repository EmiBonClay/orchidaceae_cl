import math
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import streamlit as st

from app import ImageSample


IMAGE_ROOT = Path(__file__).resolve().parents[1] / "images"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
THUMBNAIL_MAX_SIDE = 640
COLOR_ANALYSIS_MAX_SIDE = 128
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
        background=0,
    )


def make_thumbnail(image: ImageSample) -> ImageSample:
    longest_side = max(image.width, image.height)
    if longest_side <= THUMBNAIL_MAX_SIDE:
        return image

    scale = THUMBNAIL_MAX_SIDE / float(longest_side)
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


def create_palette_strip(colors: np.ndarray) -> np.ndarray:
    strip = np.empty((24, len(colors) * 40, 3), dtype=np.uint8)
    for index, color in enumerate(colors):
        strip[:, index * 40 : (index + 1) * 40] = color
    return strip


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
                        st.image(
                            load_dog_edges(path, label, dog_threshold),
                            caption="Difference of Gaussians",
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
                    st.image(
                        load_dog_edges(path, label, dog_threshold),
                        caption="Difference of Gaussians",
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
