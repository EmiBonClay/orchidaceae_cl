```text
+-----------------------------------------------------------+
|               ORCHIDACEAE CHILE | IMAGE STUDIO            |
|          Explore, compare and transform orchid images     |
+-----------------------------------------------------------+
```

🌸 **[Open the Orchidaceae Chile app](https://orchid-image-processing.streamlit.app/)**  
🖼️ Image gallery  ·  🎨 Color comparison  ·  🔬 Deep tuning  ·  📖 Methods draft

# 🌺 Orchidaceae Chile image processing

Explore Chilean Orchidaceae images, compare color palettes, and prepare
printable coloring-book pages. The reusable `ImageSample` API supports image
loading and transformations; the project does not train a classifier yet.

## ✨ App features

### 🏠 Home page

Launch the app from the project root. It opens on the research dashboard, with
links to the gallery, color comparison, deep tuning, and methods draft:

```powershell
python -m streamlit run app/gallery.py
```

The dashboard uses the Adorantissima palette and the supplied orchid portrait.
Buttons highlight in yellow when hovered. The image gallery is available from
the app navigation.

### 🖼️ Image gallery

Choose a species and browse its observations in a
two-column grid. The default is eight images per page; previews use square
canvases while preserving each photo's aspect ratio.

Choose a mode in the sidebar:

- **Simple** keeps the standard six-color K-means rendering and uses **Canny on
  HSV flower filter + histogram equalization**, default thresholds **11–69**.
- **Advanced** groups edge detection, color clusters and zones, and RGB/HSV
  masking in separate controls. Edge detection offers Canny, Difference of
  Gaussians (DoG), and Laplacian of Gaussian (LoG, with sigma and threshold
  controls). It includes an option to overlay selected edges
  on color zones and preview RGB channel masks.

The **Review matching images** section shows original images only, so image
selection is not influenced by edge or color transformations. Create a
coloring-book PDF from the selected images; the exported pages include edge
art and color guides. Select **Deep tune this observation** on a gallery card
to open its detailed analysis.

### 🔬 Deep tuning

The **Deep tuning** page analyzes one observation at a time. Compare its
original image, adjustable K-means color zones and dominant colors, Canny and
Difference of Gaussians and Laplacian of Gaussian edges, and RGB segmentation mask. RGB masking supports
per-channel ranges and additive/subtractive channel adjustments. The page also
plots separate and combined RGB histograms and a six-axis radial color-share
chart (Yellow, Red, Magenta, Blue, Cyan, Green).

### 🎨 Gavilea color comparison

The Streamlit navigation also includes a **Gavilea color comparison** page.
Select species and compare each observation's image and proportional
six-color palette. Choose **Color bars only (all observations)** for a
scrollable view grouped by species. An optional RGB filter lets you adjust the
0–255 red, green, and blue ranges; only pixels inside all three ranges are
used for matching palettes.

### 📖 Methods and transformations (draft)

The **Methods and transformations** page is an editorial draft of the image
processing techniques currently visible in the app: image preparation,
K-means color analysis, RGB/HSV filtering, and edge detection. It is
intentionally a starting point, not complete technical documentation, and is
open for collaborative revision.

### ©️ Image credits and licensing

The app's **Image credits and licensing** page explains that observation
images are sourced from iNaturalist via GBIF/`pygbif`, that licenses vary per
image, and that use is educational and non-commercial. Creator, observer, and
license metadata are not yet imported; image views link to the GBIF occurrence
record where possible and mark attribution as pending.

## 🧭 Project structure mind map

```mermaid
mindmap
  root((Orchidaceae Chile))
    app
      home.py
        Research dashboard
      gallery.py
        App entry point and gallery implementation
      pages
        0_Image Gallery.py
        1_Gavilea_Color_Comparison.py
        2_Deep_Tuning.py
          Detailed per-observation analysis
        3_Methods and Transformations.py
          Collaborative methods documentation draft
        4_Palette Study.py
        5_Image Credits and Licensing.py
      image.py
        ImageSample
        Load and transform images
        Dominant colors and quantization
      __init__.py
        Exports ImageSample
      dependencies.py
        Package installer helper
    images
      One folder per species
      Image files
    tests
      test_gallery.py
      test_image.py
    jupyter_notebooks
      Exploration and classification notebooks
    requirements.txt
    README.md
```

## 🔄 App workflow mind map

```mermaid
mindmap
  root((Streamlit app))
    Image gallery
      Choose species
      Pick images per page
      Simple
        HSV Canny defaults
        Six-color K-means
      Advanced
        Edge detection
        Color clusters and zones
        RGB and HSV masking
      Review originals
        Select images
        Export coloring-book PDF
      Deep tuning
        Choose observation
        Histograms and radial color share
        RGB mask offsets and ranges
    Gavilea comparison
      Select species
      Images and palettes
      Color bars for all observations
      Optional RGB filter
    Methods and transformations
      Image preparation
      Color analysis and filtering
      Edge detection
      Collaborative editorial draft
    ImageSample API
      Load RGB image
      Resize and grayscale
      Quantize colors
      Detect edges
```

## 📁 Image collection layout

Place image files in subfolders named for their species. The gallery reads
supported image files directly from each immediate subfolder:

Images are being 

```text
images/
├── Gavilea_araucana/
│   └── Gavilea_araucana_1230772711.jpg
└── Gavilea_odoratissima/
    └── Gavilea_odoratissima_4978374039.jpg
```

The gallery's **Image folder** setting can point to another directory with the
same species-folder layout.

## ⚙️ Set up the environment

Use Python 3.9 or newer and create a virtual environment in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate it with `source .venv/bin/activate` instead.

## 🧪 Work with image objects

```python
from app import ImageSample

image = ImageSample.load(
    "images/Gavilea_araucana/Gavilea_araucana_1230772711.jpg",
    label="Gavilea_araucana",
)

resized = image.resize((224, 224))  # (width, height)
grayscale = resized.grayscale()
features = resized.to_feature_vector()
colors, percentages = image.dominant_colors(clusters=6)
quantized = image.quantize_colors(clusters=6)
edges = image.canny_edges(lower_threshold=50, upper_threshold=150)
dog_edges = image.difference_of_gaussians(threshold=8)
log_edges = image.laplacian_of_gaussian(sigma=2.0, threshold=2)
```

Images use RGB `uint8` pixels. Transformations return new image objects and
preserve the optional label. `to_feature_vector()` returns normalized
`float32` values by default. `dominant_colors()` returns RGB cluster centers
ordered by their share of image pixels, alongside those shares as percentages.
`quantize_colors()` maps each pixel to its nearest cluster center.
`canny_edges()` returns a light-background grayscale image with dark detected
edges. `difference_of_gaussians()` returns an inverted thresholded map made by
subtracting two Gaussian-blurred grayscale images. `laplacian_of_gaussian()`
returns an inverted map of zero crossings of the Laplacian of a Gaussian-blurred
grayscale image, keeping crossings whose response changes by at least the
threshold.

## ✅ Run the tests

```powershell
python -m unittest discover -s tests
```
