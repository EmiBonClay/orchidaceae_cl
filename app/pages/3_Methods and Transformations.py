import streamlit as st

from app.ui import apply_app_styles


st.set_page_config(page_title="Methods and transformations", layout="wide")
apply_app_styles()

st.title("Methods and transformations")
st.caption(
    "Image-processing methods used in the Orchidaceae Chile app."
)

st.subheader("From observation to visual summary")
overview_columns = st.columns(3)
overview = (
    (
        "1 · Prepare",
        "Load photographs as RGB images and resize them for responsive "
        "previews and analysis.",
    ),
    (
        "2 · Transform",
        "Apply color clustering, channel filters, or edge detection to "
        "highlight different image features.",
    ),
    (
        "3 · Compare",
        "Review color zones, palettes, masks, and edge maps across "
        "observations.",
    ),
)
for column, (heading, description) in zip(overview_columns, overview):
    with column.container(border=True):
        st.markdown("#### {}".format(heading))
        st.write(description)

st.divider()
st.subheader("Methods in the app")

color_tab, transform_tab, edge_tab, comparison_tab = st.tabs(
    [
        "🎨 Color analysis",
        "🧪 Transformations",
        "〰️ Edge detection",
        "📊 Comparison",
    ]
)

with color_tab:
    st.markdown("### Representative colors and color zones")
    st.write(
        "K-means groups image pixels into a selected number of representative "
        "colors. The app uses those centers to create quantized previews and "
        "color-zone views; palette proportions reflect the share of pixels "
        "assigned to each color."
    )
    st.markdown("**Draft prompts**")

with transform_tab:
    st.markdown("### Resizing, color selection, and channel adjustments")
    st.write(
        "Images can be resized while preserving their aspect ratio. Color "
        "experiments include RGB range masks, RGB channel adjustments, mild "
        "blue/green attenuation, and HSV-based selection of yellow and "
        "white regions. Histogram equalization can adjust the HSV value "
        "channel, including for selected regions."
    )
    st.markdown("**Draft prompts**")

with edge_tab:
    st.markdown("### Canny, Difference of Gaussians, and Laplacian of Gaussian")
    st.write(
        "The app offers Canny edges from a blurred grayscale image, "
        "Difference of Gaussians (DoG) edges from two differently blurred "
        "versions, and Laplacian of Gaussian (LoG) edges. LoG blurs the "
        "grayscale image, applies the Laplacian (second derivative), and "
        "marks zero crossings of the response whose change meets a threshold; "
        "sigma controls the blur scale. Edge maps can be inspected separately "
        "or overlaid on color zones."
    )
    st.markdown("**Draft prompts**")

with comparison_tab:
    st.markdown("### Palettes, masks, and summaries")
    st.write(
        "The gallery and comparison views present quantized images and "
        "dominant-color palettes. Deep tuning also displays RGB histograms "
        "and a six-hue summary; RGB and HSV masks help explore selected "
        "parts of an observation."
    )
    st.markdown("**Draft prompts**")
