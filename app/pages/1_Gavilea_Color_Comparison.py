import math
from pathlib import Path

import streamlit as st

from app.ui import apply_app_styles, render_image_credit
from app.gallery import (
    IMAGE_ROOT,
    create_palette_composition,
    create_palette_wall,
    discover_images,
    interleave_class_images,
    load_filtered_gallery_image,
    load_gallery_image,
    load_palette_data,
)


st.set_page_config(page_title="Gavilea color comparison", layout="wide")
apply_app_styles()
st.title("Gavilea color comparison")
st.caption("Compare K-means color palettes across Gavilea observations.")

with st.expander("RGB pixel filter", expanded=False):
    rgb_filter_enabled = st.checkbox(
        "Keep only pixels inside all three RGB ranges",
        value=False,
        key="gavilea_rgb_filter_enabled",
    )
    red_column, green_column, blue_column = st.columns(3)
    with red_column:
        red_range = st.slider(
            "Red range",
            min_value=0,
            max_value=255,
            value=(0, 150),
            key="gavilea_rgb_red_range",
        )
    with green_column:
        green_range = st.slider(
            "Green range",
            min_value=0,
            max_value=255,
            value=(35, 255),
            key="gavilea_rgb_green_range",
        )
    with blue_column:
        blue_range = st.slider(
            "Blue range",
            min_value=0,
            max_value=255,
            value=(0, 170),
            key="gavilea_rgb_blue_range",
        )
    if rgb_filter_enabled:
        st.caption(
            "Pixels outside these ranges are masked; bars and palettes use only "
            "matching pixels."
        )

rgb_ranges = (
    (red_range[0], red_range[1]),
    (green_range[0], green_range[1]),
    (blue_range[0], blue_range[1]),
)

with st.sidebar:
    st.header("Compare observations")
    root_text = st.text_input(
        "Image folder", value=str(IMAGE_ROOT), key="gavilea_comparison_root"
    )
    image_root = Path(root_text).expanduser()
    if not image_root.is_dir():
        st.error("This image folder does not exist.")
        st.stop()

    images_by_class = discover_images(str(image_root))
    gavilea_species = [
        species
        for species in images_by_class
        if species.casefold().startswith("gavilea")
    ]
    if not gavilea_species:
        st.warning("No Gavilea image folders were found.")
        st.stop()

    selected_species = st.multiselect(
        "Gavilea species",
        gavilea_species,
        default=gavilea_species,
        key="gavilea_comparison_species",
    )
    display_mode = st.radio(
        "Display mode",
        ["Images and palettes", "Color bars only (all observations)"],
        key="gavilea_comparison_display_mode",
    )
    color_clusters = st.slider(
        "K-means clusters (K)",
        min_value=4,
        max_value=16,
        value=6,
        help="Choose the number of colors used for each observation.",
        key="gavilea_comparison_clusters",
    )
    page_size = None
    if display_mode == "Images and palettes":
        page_size = st.selectbox(
            "Observations per page",
            [12, 24, 48],
            index=0,
            key="gavilea_comparison_page_size",
        )

observations = [
    (species, path)
    for species, path in interleave_class_images(
        images_by_class, selected_species
    )
]

if not observations:
    st.info("Select at least one Gavilea species.")
    st.stop()

filter_state = (
    str(image_root.resolve()),
    tuple(selected_species),
    display_mode,
    page_size,
)
if st.session_state.get("gavilea_comparison_filter_state") != filter_state:
    st.session_state.gavilea_comparison_filter_state = filter_state
    st.session_state.gavilea_comparison_page = 1

st.metric("Gavilea observations", len(observations))

if display_mode == "Color bars only (all observations)":
    palettes = []
    failed_observations = []
    grouped_observations = [
        (species, path)
        for species in selected_species
        for path in images_by_class[species]
    ]
    progress = st.progress(
        0.0,
        text="Analyzing palettes for {} observations...".format(
            len(grouped_observations)
        ),
    )
    for index, (species, path) in enumerate(grouped_observations):
        filename = Path(path).stem
        prefix = species + "_"
        if filename.casefold().startswith(prefix.casefold()):
            filename = filename[len(prefix) :]
        try:
            colors, percentages = load_palette_data(
                path,
                species,
                rgb_ranges if rgb_filter_enabled else None,
                clusters=color_clusters,
            )
            palettes.append(
                (species, filename, colors, percentages)
            )
        except (OSError, ValueError) as error:
            failed_observations.append((Path(path).name, str(error)))
        if (index + 1) % 10 == 0 or index + 1 == len(grouped_observations):
            progress.progress(
                (index + 1) / float(len(grouped_observations)),
                text="Analyzed {} of {} observations".format(
                    index + 1, len(grouped_observations)
                ),
            )
    progress.empty()

    if failed_observations:
        st.warning(
            "Could not analyze {} observation(s).".format(
                len(failed_observations)
            )
        )
        with st.expander("Analysis errors"):
            for filename, error in failed_observations:
                st.text("{}: {}".format(filename, error))
    if palettes:
        st.image(
            create_palette_wall(palettes),
            caption="K={} per observation. One color bar per observation; "
            "each color's width reflects "
            "its share of image pixels.".format(color_clusters),
            width="stretch",
        )
        with st.expander("Observation credits and license metadata"):
            for species, path in grouped_observations:
                st.markdown("**{}**".format(Path(path).name))
                render_image_credit(path)
else:
    page_count = math.ceil(len(observations) / page_size)
    page = min(
        max(st.session_state.get("gavilea_comparison_page", 1), 1),
        page_count,
    )
    st.session_state.gavilea_comparison_page = page

    previous, page_status, next_page = st.columns([1, 2, 1])
    with previous:
        if st.button(
            "Previous",
            disabled=page == 1,
            width="stretch",
            key="gavilea_comparison_previous",
        ):
            st.session_state.gavilea_comparison_page = page - 1
            st.rerun()
    with page_status:
        st.caption("Page {} of {}".format(page, page_count))
    with next_page:
        if st.button(
            "Next",
            disabled=page == page_count,
            width="stretch",
            key="gavilea_comparison_next",
        ):
            st.session_state.gavilea_comparison_page = page + 1
            st.rerun()

    start = (page - 1) * page_size
    page_observations = observations[start : start + page_size]
    columns = st.columns(3)
    for index, (species, path) in enumerate(page_observations):
        with columns[index % len(columns)]:
            try:
                filename = Path(path).stem
                prefix = species + "_"
                if filename.casefold().startswith(prefix.casefold()):
                    filename = filename[len(prefix) :]

                if rgb_filter_enabled:
                    _, quantized, colors, percentages = load_filtered_gallery_image(
                        path, species, rgb_ranges, clusters=color_clusters
                    )
                else:
                    _, quantized, colors, percentages = load_gallery_image(
                        path, species, color_clusters
                    )
                st.image(
                    quantized,
                    caption="{} | {} | K={}".format(
                        species, filename, color_clusters
                    ),
                    width="stretch",
                )
                render_image_credit(path)
                st.image(
                    create_palette_composition(colors, percentages),
                    caption="Palette composition by pixel share",
                    width="stretch",
                )
                details = " | ".join(
                    "#{:02X}{:02X}{:02X}: {:.1f}%".format(
                        int(color[0]),
                        int(color[1]),
                        int(color[2]),
                        float(percentage),
                    )
                    for color, percentage in zip(colors, percentages)
                )
                st.caption(details)
            except (OSError, ValueError) as error:
                st.warning("Could not load {}: {}".format(Path(path).name, error))
