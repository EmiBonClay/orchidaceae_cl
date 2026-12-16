import streamlit as st

from app.ui import apply_app_styles


st.set_page_config(page_title="Palette study", layout="wide")
apply_app_styles()

st.title("Palette study")
st.caption(
    "A restrained orchid-inspired color draft. This exploration does not "
    "change the app theme."
)

palette = (
    (
        "Adorantissima",
        "#BDA22C",
        "Primary color for links and selected controls.",
    ),
    ("Canvas", "#FAF9F7", "Simple, warm background for the app."),
    ("Surface", "#F0EDF1", "Quiet contrast for cards and secondary areas."),
    ("Ink", "#29252B", "Main text on light backgrounds."),
    ("Muted ink", "#6F6871", "Secondary text, captions, and supporting labels."),
    ("Botanical", "#54705C", "Small accent for secondary highlights or charts."),
    ("Fine line", "#D8D3D9", "Subtle borders and dividers."),
)

for start in range(0, len(palette), 3):
    columns = st.columns(3)
    for column, (name, color, purpose) in zip(
        columns, palette[start : start + 3]
    ):
        with column.container(border=True):
            st.markdown(
                '<div style="height: 76px; background: {}; '
                'border: 1px solid #D8D3D9; border-radius: 4px;"></div>'
                .format(color),
                unsafe_allow_html=True,
            )
            st.markdown("#### {}".format(name))
            st.code(color, language=None)
            st.write(purpose)
