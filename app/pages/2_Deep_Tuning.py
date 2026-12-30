import math
from pathlib import Path
import sys
from typing import Dict

import cv2
import numpy as np
import streamlit as st

from app.ui import apply_app_styles, render_image_credit

root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from app import ImageSample
from app.gallery import IMAGE_ROOT, create_palette_composition, discover_images
from app.methods import (
    adjust_rgb_channels,
    apply_hsv_flower_filter,
    apply_rgb_filter,
    attenuate_blue_green,
    dominant_colors_for_mask,
    equalize_hsv_value,
    fit_square_canvas,
    overlay_dog_edges_on_colors,
    quantize_matching_pixels,
    resize_to_max_side,
    six_hue_percentages,
)


HUE_LABELS = ("Yellow", "Red", "Magenta", "Blue", "Cyan", "Green")


def create_hex_color_chart(percentages: np.ndarray) -> np.ndarray:
    size = 440
    center = (size // 2, size // 2)
    radius = 145
    angles = np.linspace(-math.pi / 2, 3 * math.pi / 2, 6, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))

    def radial_scale(percent: float) -> float:
        value = float(np.clip(percent, 0, 100))
        if value <= 25:
            return 0.9 * math.log1p(value) / math.log1p(25)
        return 0.9 + 0.1 * (value - 25) / 75

    def vertices(scale: float) -> np.ndarray:
        return np.rint(center + directions * radius * scale).astype(np.int32)

    chart = np.full((size, size, 3), 255, dtype=np.uint8)
    for level in (5, 10, 25, 50, 100):
        cv2.polylines(
            chart,
            [vertices(radial_scale(level))],
            isClosed=True,
            color=(210, 210, 210),
            thickness=1,
            lineType=cv2.LINE_AA,
        )
    for point in vertices(1.0):
        cv2.line(chart, center, tuple(point), (210, 210, 210), 1, cv2.LINE_AA)

    values = np.array([radial_scale(value) for value in percentages])
    data_vertices = np.rint(
        center + directions * radius * values[:, np.newaxis]
    ).astype(np.int32)
    overlay = chart.copy()
    cv2.fillPoly(overlay, [data_vertices], (196, 224, 232), lineType=cv2.LINE_AA)
    chart = cv2.addWeighted(overlay, 0.72, chart, 0.28, 0)
    cv2.polylines(
        chart,
        [data_vertices],
        isClosed=True,
        color=(60, 115, 135),
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    for direction, label, value in zip(directions, HUE_LABELS, percentages):
        point = center + direction * (radius + 35)
        text = "{} {:.1f}%".format(label, float(value))
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        )
        x = int(np.clip(point[0] - text_width / 2, 4, size - text_width - 4))
        y = int(np.clip(point[1] + text_height / 2, text_height + 4, size - 4))
        cv2.putText(
            chart,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (45, 55, 60),
            1,
            cv2.LINE_AA,
        )
    return chart


def create_histogram_chart(
    histograms: Dict[str, np.ndarray], width: int = 640, height: int = 400
) -> np.ndarray:
    if not histograms or any(values.shape != (256,) for values in histograms.values()):
        raise ValueError("each histogram must contain 256 bins")

    max_count = max(int(values.max()) for values in histograms.values())
    max_count = max(max_count, 1)
    left, right, top, bottom = 64, width - 18, 44, height - 48
    plot_width = right - left
    plot_height = bottom - top
    chart = np.full((height, width, 3), 255, dtype=np.uint8)

    for level in range(5):
        y = top + round(plot_height * level / 4)
        count = round(max_count * (4 - level) / 4)
        cv2.line(chart, (left, y), (right, y), (225, 225, 225), 1)
        cv2.putText(
            chart,
            str(count),
            (2, y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    for value in (0, 64, 128, 192, 255):
        x = left + round(plot_width * value / 255)
        cv2.line(chart, (x, top), (x, bottom), (238, 238, 238), 1)
        cv2.putText(
            chart,
            str(value),
            (x - 10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    channel_colors = {
        "Red": (210, 55, 55),
        "Green": (45, 150, 80),
        "Blue": (60, 100, 220),
        "RGB values": (65, 110, 145),
    }
    x_values = np.linspace(left, right, 256)
    legend_x = left
    for name, values in histograms.items():
        counts = np.asarray(values, dtype=np.float64)
        y_values = top + (max_count - counts) * (plot_height - 1) / max_count
        points = np.column_stack((x_values, y_values)).astype(np.int32)
        color = channel_colors.get(name, (55, 90, 130))
        cv2.polylines(chart, [points], False, color, 2, cv2.LINE_AA)
        cv2.line(chart, (legend_x, 20), (legend_x + 18, 20), color, 2)
        cv2.putText(
            chart,
            name,
            (legend_x + 24, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (45, 45, 45),
            1,
            cv2.LINE_AA,
        )
        legend_x += 110

    cv2.line(chart, (left, top), (left, bottom), (70, 70, 70), 1)
    cv2.line(chart, (left, bottom), (right, bottom), (70, 70, 70), 1)
    return chart


st.set_page_config(page_title="Deep tuning", layout="wide")
apply_app_styles()
st.title("Deep tuning")
st.caption(
    "Inspect one observation across color zones, edges, channel histograms, "
    "and RGB segmentation."
)

pending_observation = st.session_state.get("deep_tuning_observation")
pending_species = None
pending_path = None
if (
    isinstance(pending_observation, tuple)
    and len(pending_observation) == 2
    and all(isinstance(value, str) for value in pending_observation)
):
    pending_species, pending_path = pending_observation

root_default = st.session_state.get(
    "deep_tuning_root",
    st.session_state.get("gallery_root", str(IMAGE_ROOT)),
)
with st.sidebar:
    st.header("Selected observation")
    root_text = st.text_input(
        "Image folder", value=str(root_default), key="deep_tuning_root"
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
    species_index = (
        species_options.index(pending_species)
        if pending_species in species_options
        else 0
    )
    if st.session_state.get("deep_tuning_species") not in species_options:
        st.session_state["deep_tuning_species"] = species_options[species_index]
    species = st.selectbox(
        "Species",
        species_options,
        index=species_index,
        key="deep_tuning_species",
    )
    observation_options = images_by_class[species]
    default_observation = (
        pending_path
        if pending_species == species and pending_path in observation_options
        else observation_options[0]
    )
    if st.session_state.get("deep_tuning_path") not in observation_options:
        st.session_state["deep_tuning_path"] = default_observation
    selected_path = st.selectbox(
        "Observation",
        observation_options,
        format_func=lambda path: Path(path).name,
        key="deep_tuning_path",
    )

    with st.expander("🟥 Edge detection", expanded=False):
        canny_lower, canny_upper = st.slider(
            "Canny thresholds",
            min_value=0,
            max_value=255,
            value=(11, 69),
            key="deep_tuning_canny_thresholds",
        )
        dog_threshold = st.slider(
            "DoG threshold",
            min_value=0,
            max_value=64,
            value=8,
            key="deep_tuning_dog_threshold",
        )
        log_sigma = st.slider(
            "LoG sigma",
            min_value=0.5,
            max_value=4.0,
            value=2.0,
            step=0.5,
            key="deep_tuning_log_sigma",
        )
        log_threshold = st.slider(
            "LoG threshold",
            min_value=0,
            max_value=16,
            value=2,
            key="deep_tuning_log_threshold",
        )
    with st.expander("🟨 Color clusters & zones", expanded=True):
        zone_method = st.selectbox(
            "Color-zone method",
            [
                "Standard K-means",
                "Mild blue/green attenuation",
                "Histogram equalization (HSV value)",
                "HSV flower filter",
                "HSV flower filter + histogram equalization",
            ],
            key="deep_tuning_zone_method",
        )
        cluster_count = st.slider(
            "K-means clusters (K)",
            min_value=2,
            max_value=16,
            value=6,
            key="deep_tuning_clusters",
        )
        edge_overlay_method = st.selectbox(
            "Edges on color zones",
            ["None", "Canny", "DoG", "LoG", "Both"],
            key="deep_tuning_zone_edge_overlay",
        )
        attenuation_percent = 12
        if zone_method == "Mild blue/green attenuation":
            attenuation_percent = st.slider(
                "Blue/green attenuation",
                min_value=0,
                max_value=30,
                value=12,
                format="%d%%",
                key="deep_tuning_attenuation",
            )
        hsv_options = {}
        if zone_method in (
            "HSV flower filter",
            "HSV flower filter + histogram equalization",
        ):
            hsv_options["yellow_hue_range"] = st.slider(
                "Yellow hue range (OpenCV HSV)",
                min_value=0,
                max_value=179,
                value=(18, 38),
                key="deep_tuning_yellow_hue",
            )
            hsv_options["white_max_saturation"] = st.slider(
                "White: maximum saturation",
                min_value=0,
                max_value=255,
                value=55,
                key="deep_tuning_white_saturation",
            )
            hsv_options["white_min_value"] = st.slider(
                "White: minimum brightness",
                min_value=0,
                max_value=255,
                value=155,
                key="deep_tuning_white_value",
            )
            hsv_options["yellow_min_saturation"] = st.slider(
                "Yellow: minimum saturation",
                min_value=0,
                max_value=255,
                value=45,
                key="deep_tuning_yellow_saturation",
            )
            hsv_options["yellow_min_value"] = st.slider(
                "Yellow: minimum brightness",
                min_value=0,
                max_value=255,
                value=100,
                key="deep_tuning_yellow_value",
            )
    with st.expander("🟩 RGB masking", expanded=False):
        rgb_mask_enabled = st.checkbox(
            "Filter color zones by RGB ranges",
            value=False,
            key="deep_tuning_rgb_mask_enabled",
        )
        red_offset = green_offset = blue_offset = 0
        red_range = green_range = blue_range = (0, 255)
        if rgb_mask_enabled:
            red_offset = st.slider(
                "Red adjustment (+/-)",
                min_value=-255,
                max_value=255,
                value=0,
                key="deep_tuning_red_offset",
            )
            green_offset = st.slider(
                "Green adjustment (+/-)",
                min_value=-255,
                max_value=255,
                value=0,
                key="deep_tuning_green_offset",
            )
            blue_offset = st.slider(
                "Blue adjustment (+/-)",
                min_value=-255,
                max_value=255,
                value=0,
                key="deep_tuning_blue_offset",
            )
            red_range = st.slider(
                "Red range",
                min_value=0,
                max_value=255,
                value=(0, 255),
                key="deep_tuning_red_range",
            )
            green_range = st.slider(
                "Green range",
                min_value=0,
                max_value=255,
                value=(0, 255),
                key="deep_tuning_green_range",
            )
            blue_range = st.slider(
                "Blue range",
                min_value=0,
                max_value=255,
                value=(0, 255),
                key="deep_tuning_blue_range",
            )
    with st.expander("🟦 Color-wheel analysis", expanded=False):
        min_saturation = st.slider(
            "Minimum saturation",
            min_value=0,
            max_value=255,
            value=40,
            key="deep_tuning_hue_saturation",
        )
try:
    loaded_image = ImageSample.load(selected_path, label=species)
    full_resolution_pixels = loaded_image.pixels
    analysis_image = resize_to_max_side(loaded_image, 640)
    original_pixels = analysis_image.pixels
    del loaded_image, analysis_image
except (OSError, ValueError) as error:
    st.error("Could not load {}: {}".format(Path(selected_path).name, error))
    st.stop()

mask_pixels = adjust_rgb_channels(
    original_pixels, (red_offset, green_offset, blue_offset)
)
if rgb_mask_enabled:
    masked_pixels, rgb_mask = apply_rgb_filter(
        mask_pixels, (red_range, green_range, blue_range)
    )
else:
    masked_pixels = mask_pixels
    rgb_mask = np.ones(original_pixels.shape[:2], dtype=bool)

zone_pixels = original_pixels
zone_mask = np.ones(original_pixels.shape[:2], dtype=bool)
if zone_method == "Mild blue/green attenuation":
    zone_pixels = attenuate_blue_green(original_pixels, attenuation_percent)
elif zone_method == "Histogram equalization (HSV value)":
    zone_pixels = equalize_hsv_value(original_pixels)
elif zone_method in (
    "HSV flower filter",
    "HSV flower filter + histogram equalization",
):
    zone_pixels, zone_mask = apply_hsv_flower_filter(
        original_pixels,
        hsv_options["yellow_hue_range"],
        hsv_options["white_max_saturation"],
        hsv_options["white_min_value"],
        hsv_options["yellow_min_saturation"],
        hsv_options["yellow_min_value"],
        equalize_selected_value=(
            zone_method == "HSV flower filter + histogram equalization"
        ),
    )

active_mask = rgb_mask & zone_mask
if not active_mask.any():
    st.warning("The selected RGB and color-zone filters matched no pixels.")
    st.stop()

try:
    colors, color_percentages = dominant_colors_for_mask(
        zone_pixels, active_mask, cluster_count
    )
    color_zones = quantize_matching_pixels(zone_pixels, active_mask, colors)
    canny_edges = ImageSample(original_pixels).canny_edges(
        canny_lower, canny_upper
    ).pixels
    dog_edges = ImageSample(original_pixels).difference_of_gaussians(
        threshold=dog_threshold
    ).pixels
    log_edges = ImageSample(original_pixels).laplacian_of_gaussian(
        sigma=log_sigma, threshold=log_threshold
    ).pixels
except ValueError as error:
    st.error("Could not analyze this observation: {}".format(error))
    st.stop()

edge_maps = []
if edge_overlay_method in ("Canny", "Both"):
    edge_maps.append(canny_edges)
if edge_overlay_method in ("DoG", "Both"):
    edge_maps.append(dog_edges)
if edge_overlay_method == "LoG":
    edge_maps.append(log_edges)
zone_display = color_zones
if edge_maps:
    combined_edges = np.minimum.reduce(edge_maps)
    zone_display = overlay_dog_edges_on_colors(color_zones, combined_edges)
zone_display = fit_square_canvas(zone_display)
canny_display = fit_square_canvas(canny_edges, background=255)
dog_display = fit_square_canvas(dog_edges, background=255)
log_display = fit_square_canvas(log_edges, background=255)
mask_display = fit_square_canvas(masked_pixels)
dominant_color_display = create_palette_composition(
    colors, color_percentages, width=640, height=640
)

channel_histograms = {
    name: np.bincount(
        original_pixels[:, :, index].ravel().astype(np.intp, copy=False),
        minlength=256,
    )
    for index, name in enumerate(("Red", "Green", "Blue"))
}
combined_histogram = np.bincount(
    original_pixels.reshape(-1).astype(np.intp, copy=False),
    minlength=256,
)
hue_percentages = six_hue_percentages(original_pixels, min_saturation)
chromatic_share = float(hue_percentages.sum())
mask_share = float(np.count_nonzero(active_mask) * 100.0 / active_mask.size)
channel_histogram_chart = create_histogram_chart(channel_histograms)
combined_histogram_chart = create_histogram_chart(
    {"RGB values": combined_histogram}
)

st.subheader("{} — {}".format(species, Path(selected_path).name))
st.caption(
    "RGB-filtered pixels: {:.1f}% of the observation.".format(mask_share)
)

with st.container(border=True):
    st.subheader("Original observation")
    st.image(full_resolution_pixels, width=full_resolution_pixels.shape[1])
    render_image_credit(selected_path)
    st.caption(
        "Original dimensions: {} × {} pixels.".format(
            full_resolution_pixels.shape[1], full_resolution_pixels.shape[0]
        )
    )

columns = st.columns(3)
with columns[0].container(border=True):
    st.subheader("Color zones")
    st.image(zone_display, width=640)
    if edge_maps:
        st.caption("Selected edge map overlaid on the color zones.")
with columns[1].container(border=True):
    st.subheader("Dominant colors")
    st.image(dominant_color_display, width=640)
    st.caption(
        " | ".join(
            "#{:02X}{:02X}{:02X}: {:.1f}%".format(
                int(color[0]),
                int(color[1]),
                int(color[2]),
                float(percentage),
            )
            for color, percentage in zip(colors, color_percentages)
        )
    )
with columns[2].container(border=True):
    st.subheader("Six-color radial hex")
    st.image(create_hex_color_chart(hue_percentages), width=640)
    st.caption(
        "{:.1f}% of pixels meet the saturation threshold.".format(
            chromatic_share
        )
    )
    st.caption(
        "Log-scaled: 25% reaches 90% of the radius; larger values remain "
        "scaled up to 100%."
    )

columns = st.columns(3)
with columns[0].container(border=True):
    st.subheader("Canny")
    st.image(canny_display, width=640)
with columns[1].container(border=True):
    st.subheader("Difference of Gaussians")
    st.image(dog_display, width=640)
with columns[2].container(border=True):
    st.subheader("Laplacian of Gaussian")
    st.image(log_display, width=640)

columns = st.columns(2)
with columns[0].container(border=True):
    st.subheader("RGB segmentation mask")
    st.image(mask_display, width=640)
    if rgb_mask_enabled:
        st.caption(
            "{} of {} pixels match all adjusted RGB ranges.".format(
                int(np.count_nonzero(rgb_mask)), int(rgb_mask.size)
            )
        )
    else:
        st.caption("Enable RGB masking to apply channel ranges and offsets.")

columns = st.columns(2)
with columns[0].container(border=True):
    st.subheader("RGB channel histograms")
    st.image(channel_histogram_chart, width=640)
with columns[1].container(border=True):
    st.subheader("Combined RGB histogram")
    st.image(combined_histogram_chart, width=640)
