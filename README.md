# Orchidaceae Chile image processing

This project collects Chilean Orchidaceae images and explores image
classification. The `ImageSample` class provides a reusable starting point for
loading, transforming, and preparing individual images; it does not train a
classifier yet.

## Set up the environment

Use Python 3.9 or newer and create a virtual environment in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate it with `source .venv/bin/activate` instead.

## Browse the image gallery

Start the local gallery from the project root:

```powershell
python -m streamlit run app/gallery.py
```

The interface opens in your browser. Choose a species, search filenames, and
browse one species at a time in a larger two-column grid, with four images per
page by default. Image previews use identical square canvases while preserving
each photo's aspect ratio. Each image also shows a six-color K-means rendering
that maps every pixel to its nearest dominant color, plus the dominant-color
palette and percentages. Color analysis uses an image copy resized to at most
128 pixels on its longest side. In the sidebar, choose no edge map, Canny,
Difference of Gaussians (DoG), or Compare both. Adjust the Canny thresholds or
DoG threshold to tune the detected borders. The image folder field can point
to another directory whose subfolders contain images.

The Streamlit navigation also includes a Gavilea color comparison page. It
defaults to all image folders whose names start with `Gavilea`, showing each
observation as a six-color K-means image and a proportional palette strip.
Filter by species and page through the observations. Select
**Color bars only (all observations)** for one scrollable page grouped by
species, with proportional color bars and no image previews or hex-code labels.
At the top of the comparison page, enable the optional RGB filter and adjust
the 0–255 red, green, and blue ranges; matching pixels are retained in the
palette bars and image previews, while nonmatching pixels are masked.

## Work with image objects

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

Images are stored as RGB `uint8` pixels. Transformations return new image
objects and preserve the optional label. `to_feature_vector()` returns
normalized `float32` values by default, ready for a later classifier.
`dominant_colors()` returns RGB cluster centers ordered by their share of image
pixels, alongside those shares as percentages. `quantize_colors()` returns a
posterized image that maps each pixel to its nearest cluster center.
`canny_edges()` returns a light-background grayscale image with dark detected
edges. `difference_of_gaussians()` returns an inverted thresholded map made by
subtracting two Gaussian-blurred grayscale images. The gallery overlays DoG
edges on the K-means color rendering.

## Run the tests

```powershell
python -m unittest discover -s tests
```
