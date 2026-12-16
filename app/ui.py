from pathlib import Path
from typing import Optional, Union

import streamlit as st


def gbif_occurrence_id(image_path: Union[str, Path]) -> Optional[str]:
    suffix = Path(image_path).stem.rpartition("_")[2]
    return suffix if suffix.isdigit() else None


def observation_credit_text(image_path: Union[str, Path]) -> str:
    occurrence_id = gbif_occurrence_id(image_path)
    if occurrence_id is None:
        return "Image source, creator, observer, and license details pending metadata import."
    return (
        "Source: GBIF occurrence {} (iNaturalist); creator, observer, "
        "and image-license attribution pending metadata import."
    ).format(occurrence_id)


def render_image_credit(image_path: Union[str, Path]) -> None:
    occurrence_id = gbif_occurrence_id(image_path)
    if occurrence_id is None:
        st.caption(
            "Image source, creator, observer, and license details pending "
            "metadata import."
        )
        return

    st.caption(
        "Source observation: [GBIF occurrence {}]"
        "(https://www.gbif.org/occurrence/{}). Creator, observer, and "
        "image-license attribution pending metadata import.".format(
            occurrence_id, occurrence_id
        )
    )


def apply_app_styles() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="stButton"] > button,
        div[data-testid="stPageLink"] a {
            transition: background-color 140ms ease, border-color 140ms ease,
                color 140ms ease;
        }
        div[data-testid="stButton"] > button:hover,
        div[data-testid="stPageLink"] a:hover {
            background-color: #BDA22C !important;
            border-color: #BDA22C !important;
            color: #29252B !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
