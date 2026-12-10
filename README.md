# Geo-Silhouette

Turn any video (black-and-white or color) into real satellite imagery by matching every frame to coastlines, rivers, lakes, and islands from **any country**.

Powered by **ESA WorldCover 10m**, **Esri World Imagery**, **GADM boundaries**, and **PyTorch GPU** matching.

## Examples

| Japan (`JPN` — 99.6% Match) | Vietnam (`VNM` — 99.2% Match) | Philippines (`PHL` — 99.4% Match) |
| :---: | :---: | :---: |
| ![Japan example](examples/preview_jpn.png) | ![Vietnam example](examples/preview_vnm.png) | ![Philippines example](examples/preview_phl.png) |

| Italy (`ITA` — 99.5% Match) | South Korea (`KOR` — 99.3% Match) |
| :---: | :---: |
| ![Italy example](examples/preview_ita.png) | ![South Korea example](examples/preview_kor.png) |

Watch a 10-second rendered clip with audio: [examples/example_jpn.mp4](examples/example_jpn.mp4)

## How It Works

1. **Extract silhouettes** from each frame of your input `.mp4` (supports both B&W and color videos via Otsu, Adaptive, LAB Canny edges, or LAB background-distance modes).
2. **Build a Tile Bank** of real coastal, river, lake, and island patches for your chosen country (`--country ISO3`) across zoom levels `z=10–13` and 32 rotations.
3. **Match with Edge-Weighted Quadtree (`2x2 → 4x4 → 8x8`)**: flat ocean/land stays as large clean tiles while silhouette boundaries subdivide uniformly to `8x8` for sharp, recognizable shapes. Temporal smoothing prevents flickering between frames.
4. **Render & Mux**: composes a 1080×1920 vertical frame (satellite tiles + region labels + mini-map + stats) and merges back the original audio track with `ffmpeg`.

## Quick Start (Local Linux / macOS)

Requires **Python 3.10+** and **ffmpeg**.

```bash
git clone https://github.com/minsdevv/geo-silhouette.git
cd geo-silhouette

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Render a single frame

```bash
python main.py --video your_video.mp4 --country JPN --frame 120
```

### Render a video clip with audio

```bash
# Black-and-white video on Vietnam map
python main.py --video your_video.mp4 --country VNM --frame 0 --num-frames 150

# Color video on Japan map using edge extraction
python main.py --video color_video.mp4 --country JPN --binarize edge --frame 0 --num-frames 150
```

### Main CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | *(required)* | Path to your input `.mp4` video |
| `--country` | `VNM` | Any GADM ISO-3 country code (`JPN`, `KOR`, `USA`, `ITA`, `GBR`, `FRA`, `THA`, `IDN`, ...) |
| `--binarize` | `otsu` | `otsu` (B&W), `bg_diff` (colored subject on plain bg), `edge` (any complex color video), `adaptive` |
| `--frame` | `0` | Starting frame index |
| `--num-frames` | `1` | `1` exports a PNG; `>1` exports an MP4 with audio |
| `--title` | `""` | Optional top title text (blank by default) |
| `--mode` | `grid` | `grid` (fast high-detail Quadtree + Esri) or `single` (single-region Sentinel-2 L2A) |

## Fast Full-Video Rendering on Kaggle (Free 2×GPU T4)

Rendering thousands of frames is fastest on Kaggle (~3–5 minutes for a full 3.5-minute 1080×1920 video).

### Option A: Use the included notebook
Import [kaggle_geo_silhouette.ipynb](kaggle_geo_silhouette.ipynb) into Kaggle (**File → Import Notebook**).

### Option B: Generate a custom notebook via CLI
Use `build_notebook.py` to generate a ready-to-import `.ipynb` pre-configured for any country and binarization mode:

```bash
# Generate a notebook for Japan (B&W video)
python build_notebook.py --country JPN --output kaggle_jpn.ipynb

# Generate a notebook for USA (color video, edge mode, first 300 frames)
python build_notebook.py --country USA --binarize edge --num-frames 300 --output kaggle_usa.ipynb
```

### Steps on Kaggle
1. Upload your `.mp4` file under **Input → Upload** (as a **Dataset**).
2. In **Settings**: turn **Internet = On** and pick **Accelerator = GPU T4 x2** (works with 1 GPU or CPU too).
3. Click **Run All** and download the finished `.mp4` from `/kaggle/working`.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
