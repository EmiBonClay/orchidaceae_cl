# 🌺 Orchidaceae Chile image processing

Explore Chilean Orchidaceae images, compare color palettes, and prepare
printable coloring-book pages. The reusable `ImageSample` API supports image
loading and transformations; the project does not train a classifier yet.

## ✨ App features

### 🖼️ Image gallery

Launch the gallery from the project root:

```powershell
python -m streamlit run app/gallery.py
```

The gallery opens on **Gavilea odoratissima** and puts
`Gavilea_odoratissima_4978374039.jpg` first in its preview order when that
image is available. Choose a species and browse its observations in a
two-column grid. The default is eight images per page; previews use square
canvases while preserving each photo's aspect ratio.

Choose a mode in the sidebar:

- **Simple** keeps the standard six-color K-means rendering and uses **Canny on
  HSV flower filter + histogram equalization**, with thresholds **11–69**.
- **Advanced** groups edge detection, color clusters and zones, and RGB/HSV
  masking in separate controls. It includes an option to overlay selected edges
  on color zones and preview RGB channel masks.

The **Review matching images** section shows original images only, so image
selection is not influenced by edge or color transformations. Create a
coloring-book PDF from the selected images; the exported pages include edge
art and color guides. Select **Deep tune this observation** on a gallery card
to open its detailed analysis.

### 🔬 Deep tuning

The **Deep tuning** page analyzes one observation at a time. Compare its
original image, adjustable K-means color zones and dominant colors, Canny and
Difference of Gaussians edges, and RGB segmentation mask. RGB masking supports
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

## 🧭 Project structure mind map

```mermaid
mindmap
  root((Orchidaceae Chile))
    app
      gallery.py
        Species image browser
        Simple and Advanced modes
        Coloring-book PDF export
      pages
        1_Gavilea_Color_Comparison.py
        2_Deep_Tuning.py
          Detailed per-observation analysis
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
    ImageSample API
      Load RGB image
      Resize and grayscale
      Quantize colors
      Detect edges
```

## 📁 Image collection layout

Place image files in subfolders named for their species. The gallery reads
supported image files directly from each immediate subfolder:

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
```

Images use RGB `uint8` pixels. Transformations return new image objects and
preserve the optional label. `to_feature_vector()` returns normalized
`float32` values by default. `dominant_colors()` returns RGB cluster centers
ordered by their share of image pixels, alongside those shares as percentages.
`quantize_colors()` maps each pixel to its nearest cluster center.
`canny_edges()` returns a light-background grayscale image with dark detected
edges. `difference_of_gaussians()` returns an inverted thresholded map made by
subtracting two Gaussian-blurred grayscale images.

## ✅ Run the tests

```powershell
python -m unittest discover -s tests
```
