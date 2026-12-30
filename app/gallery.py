import math
from io import BytesIO
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from pathlib import Path
import sys

# Add the root directory (orchidaceae_cl) to Python's search path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
  sys.path.insert(0, str(root_dir))

from app import ImageSample
from app.ui import (
    apply_app_styles,
    observation_credit_text,
    render_image_credit,
)
from app.methods import (
    COLOR_ANALYSIS_MAX_SIDE,
    THUMBNAIL_MAX_SIDE,
    apply_hsv_flower_filter,
    apply_rgb_filter,
    attenuate_blue_green,
    dominant_colors_for_mask,
    equalize_hsv_value,
    fit_square_canvas,
    make_thumbnail,
    overlay_dog_edges_on_colors,
    quantize_gallery_pixels,
    quantize_matching_pixels,
    resize_to_max_side,
)


IMAGE_ROOT = Path(__file__).resolve().parents[1] / "images"
DEFAULT_PREVIEW_PATH = Path(
    "Gavilea_odoratissima/Gavilea_odoratissima_4978374039.jpg"
)
DEFAULT_PREVIEW_SPECIES = DEFAULT_PREVIEW_PATH.parent.name
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
COLOR_COMPARISON_ANALYSIS_MAX_SIDE = 48
GALLERY_PAGE_SIZES = [ 8, 12, 24, 48]
HSV_CANNY_EDGE_METHOD = "Canny on HSV flower filter + histogram equalization"


class ColorZoneSettings(NamedTuple):
    method: str
    clusters: int
    attenuation_percent: int
    yellow_hue_range: Tuple[int, int]
    white_max_saturation: int
    white_min_value: int
    yellow_min_saturation: int
    yellow_min_value: int
    exclude_gray: bool
    gray_max_saturation: int
    gray_max_value: int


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
def load_gallery_image(path: str, label: str, clusters: int = 6):
    """Load a preview, its K-means quantization, and its displayed palette."""
    image = ImageSample.load(path, label=label)
    thumbnail = make_thumbnail(image)
    quantized = thumbnail.quantize_colors(
        clusters=clusters,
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
    clusters: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load only the dominant colors and pixel shares for an image."""
    pixels = load_color_analysis_pixels(path, label)
    if rgb_ranges is None:
        return ImageSample(pixels).dominant_colors(
            clusters=clusters,
            max_side=COLOR_COMPARISON_ANALYSIS_MAX_SIDE,
        )

    _, mask = apply_rgb_filter(pixels, rgb_ranges)
    return dominant_colors_for_mask(pixels, mask, clusters)


@st.cache_data(max_entries=2048, show_spinner=False)
def load_color_analysis_pixels(path: str, label: str) -> np.ndarray:
    """Load a small cached RGB sample for fast palette comparisons."""
    image = ImageSample.load(path, label=label)
    return resize_to_max_side(
        image, COLOR_COMPARISON_ANALYSIS_MAX_SIDE
    ).pixels


@st.cache_data(max_entries=48, show_spinner=False)
def load_attenuated_gallery_image(
    path: str,
    label: str,
    attenuation_percent: int,
    clusters: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load K-means zones after slightly reducing green and blue channel values."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    pixels = attenuate_blue_green(image.pixels, attenuation_percent)
    quantized, colors, percentages = quantize_gallery_pixels(pixels, clusters)
    return (
        fit_square_canvas(image.pixels),
        fit_square_canvas(quantized),
        colors,
        percentages,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_equalized_gallery_image(
    path: str,
    label: str,
    clusters: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load K-means zones after equalizing the HSV value channel."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    pixels = equalize_hsv_value(image.pixels)
    quantized, colors, percentages = quantize_gallery_pixels(pixels, clusters)
    return (
        fit_square_canvas(image.pixels),
        fit_square_canvas(quantized),
        colors,
        percentages,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_hsv_filtered_gallery_image(
    path: str,
    label: str,
    yellow_hue_range: Tuple[int, int],
    white_max_saturation: int,
    white_min_value: int,
    yellow_min_saturation: int,
    yellow_min_value: int,
    equalize_selected_value: bool = False,
    clusters: int = 6,
    exclude_gray: bool = True,
    gray_max_saturation: int = 55,
    gray_max_value: int = 154,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load filtered K-means zones, optionally equalizing selected pixel values."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    filtered_pixels, mask = apply_hsv_flower_filter(
        image.pixels,
        yellow_hue_range,
        white_max_saturation,
        white_min_value,
        yellow_min_saturation,
        yellow_min_value,
        equalize_selected_value=equalize_selected_value,
        exclude_gray=exclude_gray,
        gray_max_saturation=gray_max_saturation,
        gray_max_value=gray_max_value,
    )
    analysis_pixels = load_color_analysis_pixels(path, label)
    filtered_analysis_pixels, analysis_mask = apply_hsv_flower_filter(
        analysis_pixels,
        yellow_hue_range,
        white_max_saturation,
        white_min_value,
        yellow_min_saturation,
        yellow_min_value,
        equalize_selected_value=equalize_selected_value,
        exclude_gray=exclude_gray,
        gray_max_saturation=gray_max_saturation,
        gray_max_value=gray_max_value,
    )
    colors, percentages = dominant_colors_for_mask(
        filtered_analysis_pixels, analysis_mask, clusters
    )
    quantized = quantize_matching_pixels(filtered_pixels, mask, colors)
    return (
        fit_square_canvas(image.pixels),
        fit_square_canvas(quantized),
        colors,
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
def load_hsv_flower_canny_edges(
    path: str,
    label: str,
    lower_threshold: int,
    upper_threshold: int,
    yellow_hue_range: Tuple[int, int],
    white_max_saturation: int,
    white_min_value: int,
    yellow_min_saturation: int,
    yellow_min_value: int,
    exclude_gray: bool = True,
    gray_max_saturation: int = 55,
    gray_max_value: int = 154,
) -> np.ndarray:
    """Run Canny on flower pixels after HSV filtering and value equalization."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    filtered_pixels, _ = apply_hsv_flower_filter(
        image.pixels,
        yellow_hue_range,
        white_max_saturation,
        white_min_value,
        yellow_min_saturation,
        yellow_min_value,
        equalize_selected_value=True,
        exclude_gray=exclude_gray,
        gray_max_saturation=gray_max_saturation,
        gray_max_value=gray_max_value,
    )
    return fit_square_canvas(
        ImageSample(filtered_pixels)
        .canny_edges(lower_threshold, upper_threshold)
        .pixels,
        background=255,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_coloring_book_canny_edges(
    path: str,
    label: str,
    edge_method: str,
    lower_threshold: int,
    upper_threshold: int,
    settings: ColorZoneSettings,
) -> np.ndarray:
    """Load unpadded Canny edges for a print page."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    pixels = image.pixels
    if edge_method == HSV_CANNY_EDGE_METHOD:
        pixels, _ = apply_hsv_flower_filter(
            pixels,
            settings.yellow_hue_range,
            settings.white_max_saturation,
            settings.white_min_value,
            settings.yellow_min_saturation,
            settings.yellow_min_value,
            equalize_selected_value=True,
            exclude_gray=settings.exclude_gray,
            gray_max_saturation=settings.gray_max_saturation,
            gray_max_value=settings.gray_max_value,
        )
    return ImageSample(pixels).canny_edges(
        lower_threshold, upper_threshold
    ).pixels


@st.cache_data(max_entries=256, show_spinner=False)
def load_coloring_book_preview(path: str, label: str) -> np.ndarray:
    return make_thumbnail(ImageSample.load(path, label=label)).pixels


@st.cache_data(max_entries=48, show_spinner=False)
def load_dog_edges(path: str, label: str, threshold: int):
    """Load and cache the Difference of Gaussians map for a thumbnail."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    return fit_square_canvas(
        image.difference_of_gaussians(threshold=threshold).pixels,
        background=255,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_log_edges(path: str, label: str, sigma: float, threshold: int):
    """Load and cache the Laplacian of Gaussian map for a thumbnail."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    return fit_square_canvas(
        image.laplacian_of_gaussian(sigma=sigma, threshold=threshold).pixels,
        background=255,
    )


@st.cache_data(max_entries=48, show_spinner=False)
def load_filtered_gallery_image(
    path: str,
    label: str,
    rgb_ranges: Tuple[Tuple[int, int], ...],
    clusters: int = 6,
):
    """Load a K-means preview and palette using only matching RGB pixels."""
    image = make_thumbnail(ImageSample.load(path, label=label))
    masked_pixels, mask = apply_rgb_filter(image.pixels, rgb_ranges)
    analysis_pixels = load_color_analysis_pixels(path, label)
    _, analysis_mask = apply_rgb_filter(analysis_pixels, rgb_ranges)
    colors, percentages = dominant_colors_for_mask(
        analysis_pixels, analysis_mask, clusters
    )
    quantized = quantize_matching_pixels(image.pixels, mask, colors)
    return (
        fit_square_canvas(masked_pixels),
        fit_square_canvas(quantized),
        colors,
        percentages,
    )


def load_color_zone_data(
    path: str, label: str, settings: ColorZoneSettings
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if settings.method == "Mild blue/green attenuation":
        return load_attenuated_gallery_image(
            path, label, settings.attenuation_percent, settings.clusters
        )
    if settings.method == "Histogram equalization (HSV value)":
        return load_equalized_gallery_image(path, label, settings.clusters)
    if settings.method in (
        "HSV flower filter",
        "HSV flower filter + histogram equalization",
    ):
        return load_hsv_filtered_gallery_image(
            path,
            label,
            settings.yellow_hue_range,
            settings.white_max_saturation,
            settings.white_min_value,
            settings.yellow_min_saturation,
            settings.yellow_min_value,
            equalize_selected_value=(
                settings.method == "HSV flower filter + histogram equalization"
            ),
            clusters=settings.clusters,
            exclude_gray=settings.exclude_gray,
            gray_max_saturation=settings.gray_max_saturation,
            gray_max_value=settings.gray_max_value,
        )
    return load_gallery_image(path, label, settings.clusters)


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


def pdf_image_reader(pixels: np.ndarray) -> ImageReader:
    if pixels.ndim == 3:
        image_pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    elif pixels.ndim == 2:
        image_pixels = pixels
    else:
        raise ValueError("PDF images must be grayscale or RGB")

    success, encoded = cv2.imencode(".png", image_pixels)
    if not success:
        raise ValueError("Could not encode an image for the PDF")
    return ImageReader(BytesIO(encoded.tobytes()))


def create_coloring_book_pdf(
    observations: List[Tuple[str, str]],
    edge_method: str,
    lower_threshold: int,
    upper_threshold: int,
    settings: ColorZoneSettings,
) -> bytes:
    if not observations:
        raise ValueError("No matching images are available for the coloring book")

    pdf_buffer = BytesIO()
    pdf_canvas = canvas.Canvas(pdf_buffer, pagesize=A4, pageCompression=1)
    pdf_canvas.setTitle("Orchidaceae Chile coloring book")
    page_width, page_height = A4
    margin = 26
    guide_width = 152
    guide_height = 143
    guide_x = page_width - margin - guide_width
    guide_y = 52
    main_x = margin
    main_y = guide_y + guide_height + 24
    main_width = page_width - margin * 2
    main_height = page_height - margin - main_y

    for species, path in observations:
        edges = load_coloring_book_canny_edges(
            path,
            species,
            edge_method,
            lower_threshold,
            upper_threshold,
            settings,
        )
        _, color_zones, colors, percentages = load_color_zone_data(
            path, species, settings
        )
        original_image = make_thumbnail(ImageSample.load(path, label=species))
        filename = Path(path).stem
        prefix = species + "_"
        if filename.casefold().startswith(prefix.casefold()):
            filename = filename[len(prefix) :]

        pdf_canvas.drawImage(
            pdf_image_reader(edges),
            main_x,
            main_y,
            width=main_width,
            height=main_height,
            preserveAspectRatio=True,
            anchor="c",
        )

        pdf_canvas.setFillColorRGB(1, 1, 1)
        pdf_canvas.setStrokeColorRGB(0, 0, 0)
        pdf_canvas.setLineWidth(0.7)
        pdf_canvas.rect(
            main_x - 6,
            guide_y - 6,
            guide_width + 12,
            guide_height + 12,
            fill=1,
            stroke=1,
        )
        pdf_canvas.setFillColorRGB(0, 0, 0)
        pdf_canvas.setFont("Helvetica-Bold", 8)
        pdf_canvas.drawString(main_x, guide_y + guide_height - 11, "Original image")
        pdf_canvas.drawImage(
            pdf_image_reader(original_image.pixels),
            main_x,
            guide_y + 6,
            width=guide_width,
            height=guide_height - 23,
            preserveAspectRatio=True,
            anchor="c",
        )

        pdf_canvas.setFillColorRGB(1, 1, 1)
        pdf_canvas.setStrokeColorRGB(0, 0, 0)
        pdf_canvas.setLineWidth(0.7)
        pdf_canvas.rect(
            guide_x - 6,
            guide_y - 6,
            guide_width + 12,
            guide_height + 12,
            fill=1,
            stroke=1,
        )
        pdf_canvas.setFillColorRGB(0, 0, 0)
        pdf_canvas.setFont("Helvetica-Bold", 8)
        pdf_canvas.drawString(guide_x, guide_y + guide_height - 11, "Color guide")
        pdf_canvas.drawImage(
            pdf_image_reader(color_zones),
            guide_x,
            guide_y + 25,
            width=guide_width,
            height=guide_height - 43,
            preserveAspectRatio=True,
            anchor="c",
        )
        palette = create_palette_composition(
            colors, percentages, width=600, height=40
        )
        pdf_canvas.drawImage(
            pdf_image_reader(palette),
            guide_x,
            guide_y + 5,
            width=guide_width,
            height=14,
        )

        pdf_canvas.setStrokeColorRGB(0.35, 0.35, 0.35)
        pdf_canvas.line(margin, 40, page_width - margin, 40)
        pdf_canvas.setFillColorRGB(0, 0, 0)
        pdf_canvas.setFont("Helvetica", 8)
        pdf_canvas.drawString(margin, 25, "Species: {}".format(species))
        pdf_canvas.drawRightString(
            page_width - margin, 25, "ID: {}".format(filename)
        )
        pdf_canvas.setFont("Helvetica", 6)
        pdf_canvas.drawString(margin, 11, observation_credit_text(path))
        pdf_canvas.showPage()

    pdf_canvas.save()
    return pdf_buffer.getvalue()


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


def main() -> None:
    st.set_page_config(page_title="Orchidaceae Chile image gallery", layout="wide")
    apply_app_styles()
    st.title("Orchidaceae Chile image gallery")
    st.caption("Browse the local image collection by species.")

    lower_threshold, upper_threshold = 11, 69
    attenuation_percent = 12
    yellow_hue_range = (18, 38)
    white_max_saturation = 55
    white_min_value = 155
    yellow_min_saturation = 45
    yellow_min_value = 100
    exclude_gray = True
    gray_max_saturation = 55
    gray_max_value = 154

    with st.sidebar:
        st.header("Browse")
        mode = st.radio(
            "Mode",
            ["Simple", "Advanced"],
            index=0,
            key="gallery_mode",
        )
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

        species_options = list(images_by_class)
        default_preview = image_root / DEFAULT_PREVIEW_PATH
        default_species_index = (
            species_options.index(DEFAULT_PREVIEW_SPECIES)
            if default_preview.is_file()
            else 0
        )
        species = st.selectbox(
            "Species",
            species_options,
            index=default_species_index,
            key="gallery_species",
        )
        page_size = st.selectbox(
            "Images per page",
            GALLERY_PAGE_SIZES,
            index=0,
            key="gallery_page_size",
        )
        edge_method = HSV_CANNY_EDGE_METHOD
        dog_threshold = 8
        log_sigma = 2.0
        log_threshold = 2
        color_zone_method = "Standard K-means"
        color_clusters = 6
        edge_overlay_method = "None"
        overlay_edges_on_zones = False
        rgb_mask_enabled = False
        rgb_ranges = ((0, 255), (0, 255), (0, 255))
        if mode == "Advanced":
            with st.expander("🟥 Edge detection", expanded=False):
                edge_method = st.selectbox(
                    "Method",
                    [
                        "None",
                        "Canny",
                        HSV_CANNY_EDGE_METHOD,
                        "Difference of Gaussians (DoG)",
                        "Laplacian of Gaussian (LoG)",
                        "Compare both",
                    ],
                    index=2,
                    key="gallery_edge_method",
                )
                show_canny_edges = edge_method in (
                    "Canny",
                    HSV_CANNY_EDGE_METHOD,
                    "Compare both",
                )
                show_dog_edges = edge_method in (
                    "Difference of Gaussians (DoG)",
                    "Compare both",
                )
                show_log_edges = edge_method == "Laplacian of Gaussian (LoG)"
                if show_canny_edges:
                    lower_threshold, upper_threshold = st.slider(
                        "Canny thresholds",
                        min_value=0,
                        max_value=255,
                        value=(11, 69),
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
                if show_log_edges:
                    log_sigma = st.slider(
                        "LoG sigma",
                        min_value=0.5,
                        max_value=4.0,
                        value=2.0,
                        step=0.5,
                        help="Larger sigma blurs more and keeps only broader edges.",
                        key="gallery_log_sigma",
                    )
                    log_threshold = st.slider(
                        "LoG threshold",
                        min_value=0,
                        max_value=16,
                        value=2,
                        help="Higher thresholds remove weaker Laplacian of Gaussian edges.",
                        key="gallery_log_threshold",
                    )
        else:
            show_canny_edges = edge_method in (
                "Canny",
                HSV_CANNY_EDGE_METHOD,
                "Compare both",
            )
            show_dog_edges = edge_method in (
                "Difference of Gaussians (DoG)",
                "Compare both",
            )
            show_log_edges = False
        if mode == "Advanced":
            with st.expander("🟨 Color clusters & zones", expanded=False):
                color_zone_method = st.selectbox(
                    "Color-zone method",
                    [
                        "Standard K-means",
                        "Mild blue/green attenuation",
                        "Histogram equalization (HSV value)",
                        "HSV flower filter",
                        "HSV flower filter + histogram equalization",
                    ],
                    key="gallery_color_zone_method",
                )
                color_clusters = st.slider(
                    "K-means clusters (K)",
                    min_value=4,
                    max_value=16,
                    value=6,
                    help="Choose the number of color zones to use.",
                    key="gallery_color_clusters",
                )
                edge_overlay_method = st.selectbox(
                    "Edges on color zones",
                    ["None", "Canny", "DoG", "LoG", "Both"],
                    key="gallery_zone_edge_overlay",
                )
                overlay_edges_on_zones = st.checkbox(
                    "Add selected edge detection to color zones",
                    value=False,
                    key="gallery_overlay_edges_on_zones",
                )
                if color_zone_method == "Mild blue/green attenuation":
                    attenuation_percent = st.slider(
                        "Blue/green attenuation",
                        min_value=0,
                        max_value=30,
                        value=12,
                        format="%d%%",
                        help="Reduce green and blue channel values before K-means.",
                        key="gallery_color_zone_attenuation",
                    )
            with st.expander("🟩 Masking (RGB / HSV)", expanded=False):
                rgb_mask_enabled = st.checkbox(
                    "Show RGB-channel mask preview",
                    value=False,
                    key="gallery_rgb_mask_enabled",
                )
                if rgb_mask_enabled:
                    red_range = st.slider(
                        "Red range",
                        min_value=0,
                        max_value=255,
                        value=(0, 255),
                        key="gallery_rgb_red_range",
                    )
                    green_range = st.slider(
                        "Green range",
                        min_value=0,
                        max_value=255,
                        value=(0, 255),
                        key="gallery_rgb_green_range",
                    )
                    blue_range = st.slider(
                        "Blue range",
                        min_value=0,
                        max_value=255,
                        value=(0, 255),
                        key="gallery_rgb_blue_range",
                    )
                    rgb_ranges = (red_range, green_range, blue_range)

                if color_zone_method in (
                    "HSV flower filter",
                    "HSV flower filter + histogram equalization",
                ) or edge_method == HSV_CANNY_EDGE_METHOD:
                    yellow_hue_range = st.slider(
                        "Yellow hue range (OpenCV HSV)",
                        min_value=0,
                        max_value=179,
                        value=(18, 38),
                        help="OpenCV hue uses a 0-179 scale; yellow is usually near 30.",
                        key="gallery_hsv_yellow_hue",
                    )
                    white_max_saturation = st.slider(
                        "White: maximum saturation",
                        min_value=0,
                        max_value=255,
                        value=55,
                        key="gallery_hsv_white_saturation",
                    )
                    white_min_value = st.slider(
                        "White: minimum brightness",
                        min_value=0,
                        max_value=255,
                        value=155,
                        key="gallery_hsv_white_value",
                    )
                    yellow_min_saturation = st.slider(
                        "Yellow: minimum saturation",
                        min_value=0,
                        max_value=255,
                        value=45,
                        key="gallery_hsv_yellow_saturation",
                    )
                    yellow_min_value = st.slider(
                        "Yellow: minimum brightness",
                        min_value=0,
                        max_value=255,
                        value=100,
                        key="gallery_hsv_yellow_value",
                    )
                    exclude_gray = st.checkbox(
                        "Exclude dark/mid gray tones",
                        value=True,
                        help="Mask low-saturation pixels below the selected brightness limit.",
                        key="gallery_hsv_exclude_gray",
                    )
                    gray_max_saturation = 55
                    gray_max_value = 154
                    if exclude_gray:
                        gray_max_saturation = st.slider(
                            "Gray mask: maximum saturation",
                            min_value=0,
                            max_value=255,
                            value=55,
                            key="gallery_hsv_gray_saturation",
                        )
                        gray_max_value = st.slider(
                            "Gray mask: maximum brightness",
                            min_value=0,
                            max_value=255,
                            value=154,
                            key="gallery_hsv_gray_value",
                        )

    color_zone_settings = ColorZoneSettings(
        method=color_zone_method,
        clusters=color_clusters,
        attenuation_percent=attenuation_percent,
        yellow_hue_range=yellow_hue_range,
        white_max_saturation=white_max_saturation,
        white_min_value=white_min_value,
        yellow_min_saturation=yellow_min_saturation,
        yellow_min_value=yellow_min_value,
        exclude_gray=exclude_gray,
        gray_max_saturation=gray_max_saturation,
        gray_max_value=gray_max_value,
    )

    visible_images = [
        (species, path)
        for path in images_by_class[species]
    ]
    if species == DEFAULT_PREVIEW_SPECIES and default_preview.is_file():
        visible_images.sort(
            key=lambda image: Path(image[1]).resolve() != default_preview.resolve()
        )

    if not visible_images:
        st.info("No images match these filters.")
        return

    page_count = math.ceil(len(visible_images) / page_size)
    filter_state = (str(image_root.resolve()), species, page_size)
    if st.session_state.get("gallery_filter_state") != filter_state:
        st.session_state.gallery_filter_state = filter_state
        st.session_state.gallery_page = 1

    page = min(max(st.session_state.get("gallery_page", 1), 1), page_count)
    st.session_state.gallery_page = page

    st.metric("Images in {}".format(species), len(visible_images))

    st.subheader("Choose images for the coloring book")
    st.caption(
        "Review the original matching images and select which ones to include "
        "in the PDF."
    )
    selected_images = []
    with st.expander("Review matching images", expanded=False):
        selection_columns = st.columns(3)
        for index, (label, path) in enumerate(visible_images):
            with selection_columns[index % len(selection_columns)]:
                filename = Path(path).stem
                label_prefix = label + "_"
                if filename.casefold().startswith(label_prefix.casefold()):
                    filename = filename[len(label_prefix) :]
                try:
                    original_preview = load_coloring_book_preview(path, label)
                    st.image(
                        original_preview,
                        caption="Original image | {} | {}".format(
                            label, filename
                        ),
                        width=200,
                    )
                    render_image_credit(path)
                    if st.checkbox(
                        "Include {}".format(filename),
                        value=True,
                        key="gallery_coloring_book_include_{}".format(path),
                    ):
                        selected_images.append((label, path))
                except (OSError, ValueError) as error:
                    st.warning(
                        "Could not preview {}: {}".format(Path(path).name, error)
                    )

    st.caption(
        "{} of {} images selected.".format(
            len(selected_images), len(visible_images)
        )
    )

    pdf_export_key = (
        str(image_root.resolve()),
        tuple(visible_images),
        tuple(selected_images),
        edge_method,
        lower_threshold,
        upper_threshold,
        color_zone_settings,
    )
    if st.session_state.get("gallery_coloring_book_key") != pdf_export_key:
        st.session_state.gallery_coloring_book_key = pdf_export_key
        st.session_state.pop("gallery_coloring_book_pdf", None)

    st.caption(
        "Create a printable coloring-book page for every image matching the "
        "selected species."
    )
    if st.button(
        "Create coloring-book PDF",
        width="stretch",
        key="gallery_create_coloring_book",
        disabled=not selected_images,
    ):
        st.session_state.pop("gallery_coloring_book_pdf", None)
        try:
            with st.spinner(
                "Creating PDF for {} selected images...".format(
                    len(selected_images)
                )
            ):
                st.session_state.gallery_coloring_book_pdf = (
                    create_coloring_book_pdf(
                        selected_images,
                        edge_method,
                        lower_threshold,
                        upper_threshold,
                        color_zone_settings,
                    )
                )
        except (OSError, ValueError) as error:
            st.error("Could not create coloring-book PDF: {}".format(error))

    coloring_book_pdf = st.session_state.get("gallery_coloring_book_pdf")
    if coloring_book_pdf is not None:
        st.download_button(
            "Download coloring-book PDF",
            data=coloring_book_pdf,
            file_name="{}_coloring_book.pdf".format(
                species.replace(" ", "_")
            ),
            mime="application/pdf",
            width="stretch",
            key="gallery_download_coloring_book",
        )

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
                thumbnail, quantized, colors, percentages = load_color_zone_data(
                    path, label, color_zone_settings
                )
                if show_canny_edges:
                    if edge_method == HSV_CANNY_EDGE_METHOD:
                        canny_edges = load_hsv_flower_canny_edges(
                            path,
                            label,
                            lower_threshold,
                            upper_threshold,
                            yellow_hue_range,
                            white_max_saturation,
                            white_min_value,
                            yellow_min_saturation,
                            yellow_min_value,
                            exclude_gray=exclude_gray,
                            gray_max_saturation=gray_max_saturation,
                            gray_max_value=gray_max_value,
                        )
                        canny_caption = (
                            "Canny on HSV flower filter + histogram equalization"
                        )
                    else:
                        canny_edges = load_canny_edges(
                            path, label, lower_threshold, upper_threshold
                        )
                        canny_caption = (
                            "Canny edges" if not show_dog_edges else "Canny"
                        )
                dog_edges = (
                    load_dog_edges(path, label, dog_threshold)
                    if show_dog_edges
                    else None
                )
                log_edges = (
                    load_log_edges(path, label, log_sigma, log_threshold)
                    if show_log_edges
                    else None
                )
                st.image(
                    thumbnail,
                    caption="{} | {}".format(label, filename),
                    width="stretch",
                )
                render_image_credit(path)
                if rgb_mask_enabled:
                    rgb_preview = load_coloring_book_preview(path, label)
                    masked_preview, _ = apply_rgb_filter(rgb_preview, rgb_ranges)
                    st.image(
                        masked_preview,
                        caption="RGB mask preview",
                        width="stretch",
                    )
                st.image(
                    quantized,
                    caption="{} (K={})".format(color_zone_method, color_clusters),
                    width="stretch",
                )
                selected_edge_maps = []
                if edge_overlay_method in ("Canny", "Both") and show_canny_edges:
                    selected_edge_maps.append(canny_edges)
                if edge_overlay_method in ("DoG", "Both") and show_dog_edges:
                    selected_edge_maps.append(dog_edges)
                if edge_overlay_method == "LoG" and show_log_edges:
                    selected_edge_maps.append(log_edges)
                if overlay_edges_on_zones and selected_edge_maps:
                    combined_edges = np.minimum.reduce(selected_edge_maps)
                    st.image(
                        overlay_dog_edges_on_colors(quantized, combined_edges),
                        caption="Color zones + selected edge detection",
                        width="stretch",
                    )
                if show_canny_edges and show_dog_edges:
                    edge_columns = st.columns(2)
                    with edge_columns[0]:
                        st.image(
                            canny_edges,
                            caption=canny_caption,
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
                        canny_edges,
                        caption=canny_caption,
                        width="stretch",
                    )
                elif show_dog_edges:
                    st.image(
                        overlay_dog_edges_on_colors(quantized, dog_edges),
                        caption="DoG edges on K-means colors",
                        width="stretch",
                    )
                elif show_log_edges:
                    st.image(
                        overlay_dog_edges_on_colors(quantized, log_edges),
                        caption="LoG edges on K-means colors",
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
                if st.button(
                    "Deep tune this observation",
                    key="gallery_deep_tune_{}".format(path),
                    width="stretch",
                ):
                    st.session_state["deep_tuning_observation"] = (label, path)
                    st.session_state["deep_tuning_root"] = str(image_root)
                    st.session_state["deep_tuning_species"] = label
                    st.session_state["deep_tuning_path"] = path
                    st.switch_page("pages/2_Deep_Tuning.py")
            except (OSError, ValueError) as error:
                st.warning("Could not load {}: {}".format(Path(path).name, error))


if __name__ == "__main__":
    from app.home import main as render_home

    render_home()
