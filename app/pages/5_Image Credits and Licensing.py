import streamlit as st

from app.ui import apply_app_styles


st.set_page_config(page_title="Image credits and licensing", layout="wide")
apply_app_styles()

st.title("Image credits and licensing")
st.caption("Image sources, contributor credits, and reuse information.")

st.info(
    "All content in this application is provided solely for educational and "
    "non-commercial purposes. This purpose does not replace or override the "
    "license attached to an individual image."
)

st.subheader("Image sources")
st.write(
    "The image collection is sourced from iNaturalist observations accessed "
    "through GBIF using the `pygbif` package. Image filenames include GBIF "
    "occurrence identifiers where available, so source records can be opened "
    "from image captions."
)

st.subheader("Licenses vary by image")
st.write(
    "Each image retains the license selected by its contributor. iNaturalist "
    "supports Creative Commons licensing, but permissions and attribution "
    "requirements can differ between images; some content may have more "
    "restrictive rights. Do not assume one license applies to the whole "
    "collection."
)
st.markdown(
    "[Read iNaturalist's guidance on Creative Commons image licensing]"
    "(https://www.inaturalist.org/posts/10306-creative-commons-licensing-on-images)."
)
st.caption(
    "Check the specific observation and image license before reusing or "
    "redistributing an image."
)

st.subheader("Per-observation attribution")
st.write(
    "A complete credit should identify the image creator/photographer, link "
    "to its source observation, and state the image's license. The observer "
    "will also be credited where the source metadata provides that information."
)
st.warning(
    "Creator, observer, and per-image license metadata have not yet been "
    "imported into the app. Current image captions link to the GBIF occurrence "
    "record when its identifier is available and mark the remaining "
    "attribution as pending. Do not treat this placeholder as a completed "
    "credit or a statement of reuse permission."
)

st.subheader("Homepage image")
st.write(
    "The homepage portrait was supplied separately from the downloaded "
    "observation collection. Its original source and license should be "
    "confirmed before external reuse."
)
