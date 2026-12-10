# Geo-Silhouette

Render any black-and-white or color video as real satellite imagery matching coastlines, rivers, lakes, and islands of **Vietnam** (or **any country** by ISO-3 code) using **ESA WorldCover 10m**, **Esri World Imagery**, **Sentinel-2 L2A**, and **Copernicus DEM GLO-30**.

## Features
- **High-Detail Adaptive Quadtree (`2x2 → 4x4 → 8x8`)** with **Edge-Weighted Matching** (`4×` contour weight) and **Uniform Contour Depth** (~96–99.6% MATCH).
- **Temporal Hysteresis (`sticky_bonus`)** to prevent frame-to-frame tile flickering.
- **Multi-Country Support**: Pass any GADM ISO-3 code (`--country VNM`, `JPN`, `KOR`, `THA`, `IDN`, `ITA`, `GBR`, `FRA`, `USA`, ...).
- **B&W & Color Video Support**: `--binarize otsu | adaptive | edge | bg_diff` (3-channel LAB Canny & LAB border-distance segmentation).
- **Kaggle 2×GPU T4 Notebook** ([kaggle_geo_silhouette.ipynb](kaggle_geo_silhouette.ipynb)): FP16 Tensor Core matching across 2 GPUs, 32-thread tile pre-fetching, and direct `ffmpeg` raw-RGB piping (~3–5 min for a full 6,572-frame 1080×1920 MP4 with original audio).

## Quick Start (Linux)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Render 1 frame (default: Quadtree mode, Vietnam)
.venv/bin/python main.py --video /path/to/video.mp4 --frame 120

# Render a clip with Japan map & color edge extraction
.venv/bin/python main.py --video /path/to/color.mp4 --country JPN --binarize edge --num-frames 150

# Run automated tests
.venv/bin/python -m unittest discover -s tests -v
```

## Kaggle GPU T4 x2 Usage
1. Upload your input `.mp4` as a Kaggle **Dataset**.
2. In Kaggle Settings: set **Accelerator = GPU T4 x2** and **Internet = On**.
3. **File → Import Notebook** → select `kaggle_geo_silhouette.ipynb`.
4. Adjust `COUNTRY` (`'VNM'`, `'JPN'`, ...), `BINARIZE_MODE`, and click **Run All**.
