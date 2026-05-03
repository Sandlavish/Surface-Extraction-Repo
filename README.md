# White Light Interferometry – Step Height Analysis

A Python tool for measuring nanometre-scale step heights from White Light Interferometry (WLI) image stacks. Processes multiple datasets in batch, extracts a height map for each, applies the prescribed 5W × 5W analysis, and produces 2D/3D figures, an interactive HTML surface, and a summary CSV with repeatability statistics.

## What the script does

1. **Loads** a stack of BMP frames per dataset, each labelled with its z-position.
2. **Extracts a height map** using a bandpass-filtered Hilbert envelope with centre-of-mass sub-pixel peak refinement.
3. **Locates the target pit** at a configurable normalised image coordinate.
4. **Crops** a 5W × 5W region around it (W = half pit width).
5. **Levels** the region using a least-squares plane fitted only to the 1W outer border (the upper reference surface).
6. **Computes the step height** as `mean(border) − mean(central 1W × 1W pit)`, in nanometres.
7. **Saves outputs** per dataset and an aggregate summary across all datasets.

## Analysis geometry

```
┌─────────────────────┐  ← 5W total
│  1W border          │  ← upper surface reference
│  ┌───────────────┐  │
│  │  central 1W²  │  │  ← lower surface (pit)
│  └───────────────┘  │
└─────────────────────┘
```

## Requirements

```bash
pip install numpy scipy matplotlib pillow plotly
```

Plotly is optional — without it the interactive HTML surfaces are skipped, everything else still runs.

## Configuration

Edit the constants near the top of `wli_analysis.py`:

| Constant | Meaning |
|---|---|
| `DATASET_ROOT` | Folder containing one subfolder per scan (each holds the BMP stack). |
| `OUTPUT_DIR` | Where figures and CSV are written. |
| `SQUARE_CENTRE_NORM` | `(x, y)` location of the pit as a fraction of image size. |
| `PIT_WIDTH_UM` | Known physical width of the pit (µm). |
| `DOWNSAMPLE` | Pixel binning factor (8 = fast preview, 4 = higher res, more RAM). |
| `PIXEL_PITCH_UM` | Native camera pixel pitch (µm). |

## Running

```bash
python wli_analysis.py
```

## Outputs

Per dataset (under `OUTPUT_DIR/<dataset_name>/`):
- `diagnostic_*.png` — annotated 2D height map plus mid-row cross-section.
- `surface_3d_*.png` — static 3D surface render.
- `surface_3d_*.html` — interactive Plotly surface (if Plotly is installed).
- `region_data_*.csv` — raw levelled height region.

Aggregate (in `OUTPUT_DIR/`):
- `step_height_results.csv` — per-dataset step heights plus mean, σ, SEM, n.
- `step_height_barchart.png` — bar chart with mean and ±1σ band.
- `average_surface.png` — averaged height map and pixel-wise σ across datasets.
- `average_surface_3d.png` / `.html` — averaged 3D surface.

The console prints a results table ending with `mean ± σ` (1σ) and `mean ± SEM`.

## Input file format

Each dataset folder must contain BMP frames named so that the frame index and z-position can be parsed:

```
image_<index>_position_<z_in_mm>.bmp
```

Frames are sorted by index; positions (mm) are converted to µm internally.
