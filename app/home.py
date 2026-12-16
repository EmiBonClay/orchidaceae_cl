from pathlib import Path

import streamlit as st

from app.ui import apply_app_styles, render_image_credit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HERO_IMAGE = PROJECT_ROOT / "images" / "homepage_orchid.jpg"


def main() -> None:
    st.set_page_config(
        page_title="Orchidaceae Chile",
        page_icon="🌺",
        layout="wide",
    )
    apply_app_styles()

    with st.container(border=True):
        introduction, portrait = st.columns([1.2, 1])
        with introduction:
            st.caption("FIELD GUIDE  /  CHILEAN ORCHIDS")
            st.title("Orchidaceae Chile")
            st.write(
                "Explore Chilean orchid observations through photography, "
                "color analysis, and image transformations."
            )
            st.page_link(
                "pages/0_Image Gallery.py",
                label="Browse the image gallery",
                icon=":material/photo_library:",
            )
        with portrait:
            st.image(
                str(HERO_IMAGE),
                caption="Chilean orchids",
                width="stretch",
            )
            render_image_credit(HERO_IMAGE)

    st.divider()
    st.subheader("Choose a workspace")
    st.caption("Open a tool to explore the collection in more detail.")

    workspaces = (
        (
            "Image gallery",
            "Browse observations by species and prepare coloring-book pages.",
            "pages/0_Image Gallery.py",
            ":material/collections:",
        ),
        (
            "Gavilea color comparison",
            "Compare observation palettes and filter pixels by RGB ranges.",
            "pages/1_Gavilea_Color_Comparison.py",
            ":material/palette:",
        ),
        (
            "Deep tuning",
            "Inspect color zones, masks, edge maps, and histograms.",
            "pages/2_Deep_Tuning.py",
            ":material/tune:",
        ),
        (
            "Methods and transformations",
            "Review the current draft of image-processing methods.",
            "pages/3_Methods and Transformations.py",
            ":material/menu_book:",
        ),
        (
            "Image credits and licensing",
            "Review image sources, licenses, and attribution status.",
            "pages/5_Image Credits and Licensing.py",
            ":material/copyright:",
        ),
    )

    for start in range(0, len(workspaces), 2):
        columns = st.columns(2)
        for column, (title, description, page, icon) in zip(
            columns, workspaces[start : start + 2]
        ):
            with column.container(border=True):
                st.markdown("#### {}".format(title))
                st.write(description)
                st.page_link(page, label="Open workspace", icon=icon)

    with st.expander("About the visual palette"):
        st.write(
            "Adorantissima `#BDA22C` is the primary accent, paired with "
            "simple warm-neutral backgrounds."
        )
