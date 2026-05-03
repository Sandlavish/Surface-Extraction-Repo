"""
White Light Interferometry – Multi-Dataset Step Height Analysis
===============================================================
Follows the prescribed analysis method:
  1. Locate the target pit in the height map
  2. Extract a 5W x 5W region centred on the pit  (W = half pit width)
  3. Level the whole region using only the 1W outer border (upper surface)
  4. Step height = mean(1W border) - mean(central 1W x 1W region)

HOW TO USE
----------
1. Set DATASET_ROOT  →  folder containing all your dataset subfolders
2. Set OUTPUT_DIR    →  where to save figures and CSV
3. Set SQUARE_CENTRE_NORM  →  (x, y) as fraction of image size, e.g. (0.65, 0.30)
4. Set PIT_WIDTH_UM  →  known physical width of the pit in µm
5. Run:  python wli_analysis.py

REQUIREMENTS (install once):
    pip install numpy scipy matplotlib pillow plotly
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
from scipy.signal import hilbert, butter, filtfilt
from scipy.ndimage import median_filter

import sys
print(f"[INFO] Python executable: {sys.executable}")
try:
    import plotly.graph_objects as go
    import plotly
    HAS_PLOTLY = True
    print(f"[INFO] plotly {plotly.__version__} is available — interactive 3D HTML will be saved.")
except ImportError:
    HAS_PLOTLY = False
    print("WARNING: plotly NOT installed for this Python interpreter.")
    print(f"         Install with:  {sys.executable} -m pip install plotly")

# ===========================================================================
#  >>>  CONFIGURATION – edit these  <<<
# ===========================================================================

# Folder containing all dataset subfolders (each subfolder = one scan)
DATASET_ROOT = r"/Users/apoorvtewari/Documents/today pt2/"

# Output folder
OUTPUT_DIR = r"/Users/apoorvtewari/Downloads/Huddersfield_Output/"

# Centre of the target pit as a fraction of (image_width, image_height)
# e.g. (0.65, 0.30) = 65% across, 30% down in the downsampled image
# Run once and check the diagnostic PNG to confirm it's on the right square
SQUARE_CENTRE_NORM = (0.643, 0.254)

# Physical width of the pit in µm  (check your calibration certificate,
# or estimate from the height map — the squares look ~200 µm wide)
PIT_WIDTH_UM = 672.0   # µm — measured directly from height map (35px × 19.2µm/px)

# Downsampling factor (8 = fast preview; 4 = higher res but needs ~8 GB RAM)
DOWNSAMPLE = 8

# Original camera pixel pitch in µm
PIXEL_PITCH_UM = 2.4

# ===========================================================================
#  DERIVED CONSTANTS  (auto-calculated — do not edit)
# ===========================================================================
PX_UM      = DOWNSAMPLE * PIXEL_PITCH_UM          # µm per binned pixel
W_PX       = int(round((PIT_WIDTH_UM / 2) / PX_UM))  # W in binned pixels
CROP_HALF  = int(round(2.5 * W_PX))               # half of 5W crop
BORDER_PX  = W_PX                                  # 1W border thickness

# ===========================================================================
#  HELPER FUNCTIONS
# ===========================================================================

def load_stack(folder, downsample=8):
    """Load all BMP images sorted by frame index. Returns (stack, positions)."""
    bmp_files = sorted(
        [f for f in os.listdir(folder) if f.lower().endswith('.bmp')],
        key=lambda f: int(re.search(r'image_(\d+)_', f).group(1))
    )
    if not bmp_files:
        raise FileNotFoundError(f"No BMP files found in: {folder}")

    positions = np.array([
        float(re.search(r'_position_(.+)\.bmp', f).group(1))
        for f in bmp_files
    ])

    imgs = []
    for f in bmp_files:
        img = Image.open(os.path.join(folder, f))
        if downsample > 1:
            img = img.reduce(downsample)
        imgs.append(np.array(img, dtype=np.float32))

    return np.array(imgs), positions   # [Nz, H, W]


def extract_height_map(stack, positions):
    """
    Bandpass-filtered Hilbert envelope with centre-of-mass sub-pixel refinement.
    Returns height_map [H, W] in µm.
    """
    Nz, H, W = stack.shape
    z_um    = (positions - positions[0]) * 1e3
    step_um = float(np.mean(np.diff(z_um)))

    # Estimate dominant fringe frequency
    freqs   = np.fft.rfftfreq(Nz, d=step_um)
    cy, cx  = H // 2, W // 2
    offsets = [(0,0),(5,0),(-5,0),(0,5),(0,-5),(8,8),(-8,8)]
    avg_fft = np.zeros(len(freqs))
    for dx, dy in offsets:
        px_ = int(np.clip(cx + dx, 0, W-1))
        py_ = int(np.clip(cy + dy, 0, H-1))
        s   = stack[:, py_, px_].astype(np.float64)
        s  -= s.mean()
        avg_fft += np.abs(np.fft.rfft(s))
    peak_freq = freqs[np.argmax(avg_fft[1:]) + 1]

    # Butterworth bandpass ±60% around carrier
    nyq = 1.0 / (2.0 * step_um)
    f_lo = max(peak_freq * 0.5, 0.01)
    f_hi = min(peak_freq * 1.6, nyq * 0.98)
    b, a = butter(4, [f_lo / nyq, f_hi / nyq], btype='band')

    # DC removal + bandpass (native axis handling is faster than apply_along_axis)
    sig    = stack.astype(np.float64) - stack.mean(axis=0, keepdims=True)
    sig_bp = filtfilt(b, a, sig, axis=0)

    # Hilbert envelope
    env = np.abs(hilbert(sig_bp, axis=0))

    # Vectorised centre-of-mass sub-pixel peak (±WINDOW frames around argmax)
    WINDOW   = 12
    peak_idx = np.argmax(env, axis=0)                      # [H, W]
    env_pad  = np.pad(env,  ((WINDOW, WINDOW), (0, 0), (0, 0)),
                      mode='constant', constant_values=0.0)
    z_pad    = np.pad(z_um, (WINDOW, WINDOW), mode='edge')

    offs     = np.arange(2 * WINDOW + 1)
    idx_z    = peak_idx[None, :, :] + offs[:, None, None]  # [2W+1, H, W]
    row_idx  = np.arange(H)[None, :, None]
    col_idx  = np.arange(W)[None, None, :]

    e_win    = env_pad[idx_z, row_idx, col_idx]            # [2W+1, H, W]
    z_win    = z_pad[idx_z]                                # [2W+1, H, W]

    den      = e_win.sum(axis=0)
    num      = (e_win * z_win).sum(axis=0)
    hmap     = np.where(den > 0, num / den, z_um[peak_idx]).astype(np.float64)

    # Flip z so physical pits appear as pits (scan direction makes them read as humps)
    hmap = -hmap

    return hmap, z_um, peak_freq


def extract_step_height(height_map, centre_norm, crop_half, border_px):
    """
    Implements the prescribed 5W x 5W analysis:

      ┌─────────────────────┐  ← 5W total
      │  1W border           │  ← upper surface reference
      │  ┌───────────────┐  │
      │  │  central 1W²  │  │  ← lower surface (pit)
      │  └───────────────┘  │
      └─────────────────────┘

    Step height = mean(border) - mean(pit centre)

    Returns:
        step_height_nm  : float (nm)
        region_levelled : 2D array, levelled 5W x 5W crop (µm)
        masks           : dict with 'border' and 'pit' boolean arrays
    """
    H_full, W_full = height_map.shape
    cx = int(centre_norm[0] * W_full)
    cy = int(centre_norm[1] * H_full)

    x0 = max(0,       cx - crop_half)
    x1 = min(W_full,  cx + crop_half)
    y0 = max(0,       cy - crop_half)
    y1 = min(H_full,  cy + crop_half)

    region   = height_map[y0:y1, x0:x1].copy()
    H_r, W_r = region.shape
    yy, xx   = np.mgrid[0:H_r, 0:W_r]

    # 1W outer border mask (upper surface)
    bw = border_px
    border_mask = np.zeros((H_r, W_r), dtype=bool)
    border_mask[:bw, :]  = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw]  = True
    border_mask[:, -bw:] = True

    # Level using border pixels only (as instructed — no global form removal)
    A = np.column_stack([
        xx[border_mask].astype(np.float64),
        yy[border_mask].astype(np.float64),
        np.ones(border_mask.sum())
    ])
    c, _, _, _ = np.linalg.lstsq(
        A, region[border_mask].astype(np.float64), rcond=None
    )
    plane    = c[0]*xx + c[1]*yy + c[2]
    levelled = median_filter(region - plane, size=3)

    # Central 1W x 1W pit mask (lower surface)
    half_r   = H_r // 2
    half_c   = W_r // 2
    pit_half = bw // 2  # central 1W×1W region: half-size = W/2
    pit_mask = np.zeros((H_r, W_r), dtype=bool)
    pit_mask[
        half_r - pit_half : half_r + pit_half,
        half_c - pit_half : half_c + pit_half
    ] = True

    # Step height = mean(upper) - mean(lower)
    mean_upper     = float(levelled[border_mask].mean())
    mean_lower     = float(levelled[pit_mask].mean())
    step_height_nm = abs(mean_upper - mean_lower) * 1000.0   # abs: pit is higher in z-map

    masks = {'border': border_mask, 'pit': pit_mask}
    return step_height_nm, levelled, masks


def save_diagnostic(region, masks, px_um, step_nm, title, filepath):
    """2D annotated map + cross-section profile."""
    H_r, W_r = region.shape
    ext = [0, W_r * px_um, H_r * px_um, 0]

    _, axes = plt.subplots(1, 2, figsize=(13, 5))

    im = axes[0].imshow(region, cmap='RdYlBu_r', extent=ext,
                        vmin=np.percentile(region, 1),
                        vmax=np.percentile(region, 99),
                        interpolation='bilinear')
    plt.colorbar(im, ax=axes[0], label='Height (µm)')

    # Coloured overlays showing the two measurement regions
    overlay = np.zeros((*region.shape, 4))
    overlay[masks['border']] = [1.0, 0.7, 0.0, 0.40]   # amber = upper surface
    overlay[masks['pit']]    = [0.0, 0.5, 1.0, 0.50]   # blue  = pit
    axes[0].imshow(overlay, extent=ext)
    axes[0].set_title(f'{title}\nStep height = {step_nm:.1f} nm', fontweight='bold')
    axes[0].set_xlabel('x (µm)'); axes[0].set_ylabel('y (µm)')

    # Cross-section through the middle row
    mid      = H_r // 2
    x_um_arr = np.arange(W_r) * px_um
    axes[1].plot(x_um_arr, region[mid, :] * 1000, 'steelblue', lw=1.5, label='Profile')
    axes[1].axhline(region[masks['border']].mean() * 1000,
                    color='orange', ls='--', lw=1.8, label=f'Upper mean ({region[masks["border"]].mean()*1000:.1f} nm)')
    axes[1].axhline(region[masks['pit']].mean() * 1000,
                    color='royalblue', ls='--', lw=1.8, label=f'Pit mean ({region[masks["pit"]].mean()*1000:.1f} nm)')
    axes[1].set_xlabel('x (µm)'); axes[1].set_ylabel('Height (nm)')
    axes[1].set_title('Cross-section (mid row)', fontweight='bold')
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
    axes[1].annotate(f'Step = {step_nm:.1f} nm',
                     xy=(0.05, 0.08), xycoords='axes fraction', fontsize=11,
                     fontweight='bold',
                     bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    plt.tight_layout()
    plt.savefig(filepath, dpi=130, bbox_inches='tight')
    plt.close()


def save_3d_plot(region, px_um, title, filepath, step_nm=None):
    """3D surface plot."""
    H_r, W_r = region.shape
    XX, YY   = np.meshgrid(np.arange(W_r) * px_um, np.arange(H_r) * px_um)

    fig  = plt.figure(figsize=(11, 8))
    ax   = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(XX, YY, region, cmap='RdYlBu_r',
                           linewidth=0, antialiased=True,
                           rcount=150, ccount=150,
                           vmin=np.percentile(region, 1),
                           vmax=np.percentile(region, 99))
    fig.colorbar(surf, ax=ax, shrink=0.45, pad=0.08, label='Height (µm)')
    ax.set_xlabel('x (µm)', labelpad=8)
    ax.set_ylabel('y (µm)', labelpad=8)
    ax.set_zlabel('Height (µm)', labelpad=8)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=15)
    ax.view_init(elev=35, azim=-55)
    if step_nm is not None:
        ax.text2D(0.02, 0.93, f'Step height = {step_nm:.1f} nm',
                  transform=ax.transAxes, fontsize=10,
                  bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
    plt.tight_layout()
    plt.savefig(filepath, dpi=130, bbox_inches='tight')
    plt.close()


def save_3d_plot_interactive(region, px_um, title, filepath, step_nm=None):
    """Interactive 3D surface saved as standalone HTML (Plotly)."""
    if not HAS_PLOTLY:
        return False
    H_r, W_r = region.shape
    x = np.arange(W_r) * px_um
    y = np.arange(H_r) * px_um
    vmin = float(np.percentile(region, 1))
    vmax = float(np.percentile(region, 99))

    fig = go.Figure(data=[go.Surface(
        x=x, y=y, z=region,
        colorscale='RdBu_r', cmin=vmin, cmax=vmax,
        colorbar=dict(title='Height (µm)'),
        contours={"z": {"show": True, "usecolormap": True,
                         "highlightcolor": "limegreen", "project_z": True}},
    )])
    annotation = f'{title}'
    if step_nm is not None:
        annotation += f'<br>Step height = {step_nm:.1f} nm'
    fig.update_layout(
        title=annotation,
        scene=dict(
            xaxis_title='x (µm)',
            yaxis_title='y (µm)',
            zaxis_title='Height (µm)',
            aspectmode='cube',
        ),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    fig.write_html(filepath, include_plotlyjs='cdn', full_html=True)
    return True


# ===========================================================================
#  DATASET DISCOVERY
# ===========================================================================

def find_dataset_folders(root):
    """Return all subfolders containing BMP files, or root itself."""
    folders = []
    for entry in sorted(os.scandir(root), key=lambda e: e.name):
        if entry.is_dir():
            if any(f.lower().endswith('.bmp') for f in os.listdir(entry.path)):
                folders.append(entry.path)
    if not folders:
        if any(f.lower().endswith('.bmp') for f in os.listdir(root)):
            folders.append(root)
    return folders


# ===========================================================================
#  MAIN
# ===========================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 55)
    print("WLI Step Height Analysis")
    print("=" * 55)
    print(f"Pixel pitch (binned):  {PX_UM:.1f} µm/px")
    print(f"W (half pit width):    {W_PX} px  =  {W_PX * PX_UM:.0f} µm")
    print(f"Crop window (5W):      {2*CROP_HALF} px  =  {2*CROP_HALF * PX_UM:.0f} µm")
    print(f"Border thickness (1W): {BORDER_PX} px  =  {BORDER_PX * PX_UM:.0f} µm")
    print()

    dataset_folders = find_dataset_folders(DATASET_ROOT)
    if not dataset_folders:
        print(f"ERROR: No datasets found under:\n  {DATASET_ROOT}")
        return

    print(f"Found {len(dataset_folders)} dataset(s):")
    for f in dataset_folders:
        print(f"  {os.path.basename(f)}")

    results = []

    for idx, folder in enumerate(dataset_folders):
        name = os.path.basename(folder)
        print(f"\n[{idx+1}/{len(dataset_folders)}] {name}")

        try:
            print("  Loading images...")
            stack, positions = load_stack(folder, downsample=DOWNSAMPLE)
            print(f"  Stack: {stack.shape}  z-range: {(positions[-1]-positions[0])*1e3:.2f} µm")

            print("  Extracting height map (~1-2 min)...")
            hmap, _, carrier = extract_height_map(stack, positions)
            print(f"  Carrier frequency: {carrier:.3f} cyc/µm")

            step_nm, region, masks = extract_step_height(
                hmap, SQUARE_CENTRE_NORM, CROP_HALF, BORDER_PX
            )
            print(f"  Step height: {step_nm:.1f} nm")

            results.append({'name': name, 'step_nm': step_nm, 'region': region})

            tag = f'{idx+1:02d}_{name[:25]}'
            safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('_') or f'dataset_{idx+1}'
            dataset_out_dir = os.path.join(OUTPUT_DIR, safe_name)
            os.makedirs(dataset_out_dir, exist_ok=True)
            save_diagnostic(
                region, masks, PX_UM, step_nm,
                title=f'Dataset {idx+1}: {name[:40]}',
                filepath=os.path.join(dataset_out_dir, f'diagnostic_{tag}.png')
            )
            save_3d_plot(
                region, PX_UM,
                title=f'Dataset {idx+1}: {name[:40]}',
                filepath=os.path.join(dataset_out_dir, f'surface_3d_{tag}.png'),
                step_nm=step_nm
            )
            save_3d_plot_interactive(
                region, PX_UM,
                title=f'Dataset {idx+1}: {name[:40]}',
                filepath=os.path.join(dataset_out_dir, f'surface_3d_{tag}.html'),
                step_nm=step_nm
            )
            np.savetxt(
                os.path.join(dataset_out_dir, f'region_data_{tag}.csv'),
                region, delimiter=','
            )
            print(f"  Figures saved to: {os.path.basename(dataset_out_dir)}")

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()
            continue

    if not results:
        print("\nNo results to summarise.")
        return

    # =========================================================================
    #  SUMMARY STATISTICS
    # =========================================================================
    step_vals = np.array([r['step_nm'] for r in results])
    n         = len(step_vals)
    mean_step = step_vals.mean()
    std_step  = step_vals.std(ddof=1)
    sem_step  = std_step / np.sqrt(n)

    print("\n" + "="*55)
    print("STEP HEIGHT RESULTS")
    print("="*55)
    print(f"{'Dataset':<35} {'Step (nm)':>10}")
    print("-"*55)
    for r in results:
        print(f"{r['name'][:35]:<35} {r['step_nm']:>10.1f}")
    print("-"*55)
    print(f"{'Mean':35} {mean_step:>10.1f}")
    print(f"{'Std dev (1σ)':35} {std_step:>10.1f}")
    print(f"{'Std error of mean':35} {sem_step:>10.1f}")
    print(f"{'Min':35} {step_vals.min():>10.1f}")
    print(f"{'Max':35} {step_vals.max():>10.1f}")
    print("="*55)
    print(f"\nFinal result: {mean_step:.1f} ± {std_step:.1f} nm  (1σ, n={n})")
    print(f"              {mean_step:.1f} ± {sem_step:.1f} nm  (standard error of mean)")

    # =========================================================================
    #  CSV
    # =========================================================================
    csv_path = os.path.join(OUTPUT_DIR, 'step_height_results.csv')
    with open(csv_path, 'w') as f:
        f.write('dataset,step_height_nm\n')
        for r in results:
            f.write(f"{r['name']},{r['step_nm']:.2f}\n")
        f.write(f"\nmean,{mean_step:.2f}\n")
        f.write(f"std_dev,{std_step:.2f}\n")
        f.write(f"std_error_mean,{sem_step:.2f}\n")
        f.write(f"n,{n}\n")
    print(f"\nCSV saved: {csv_path}")

    # =========================================================================
    #  SUMMARY FIGURES
    # =========================================================================

    # Bar chart
    _, ax = plt.subplots(figsize=(max(8, n * 1.2), 5))
    x      = np.arange(n)
    labels = [r['name'][:20] for r in results]
    ax.bar(x, step_vals, color='steelblue', edgecolor='white', alpha=0.85, zorder=3)
    ax.axhline(mean_step, color='red', lw=2, ls='--',
               label=f'Mean = {mean_step:.1f} nm', zorder=4)
    ax.fill_between([-0.5, n - 0.5],
                    mean_step - std_step, mean_step + std_step,
                    color='red', alpha=0.12,
                    label=f'±1σ = {std_step:.1f} nm', zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Step height (nm)', fontsize=11)
    ax.set_title('Step Height Across All Datasets', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, axis='y', alpha=0.3, zorder=1)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'step_height_barchart.png'),
                dpi=130, bbox_inches='tight')
    plt.close()

    # Average height map + pixel-wise std dev
    # Crop all regions to the common (min) shape in case edge-clipping made them differ
    regions_raw = [r['region'] for r in results]
    min_h = min(r.shape[0] for r in regions_raw)
    min_w = min(r.shape[1] for r in regions_raw)
    regions_cropped = [r[:min_h, :min_w] for r in regions_raw]
    all_regions = np.stack(regions_cropped, axis=0)
    avg_region  = all_regions.mean(axis=0)
    std_region  = all_regions.std(axis=0)
    H_r, W_r    = avg_region.shape
    ext         = [0, W_r * PX_UM, H_r * PX_UM, 0]

    _, axes = plt.subplots(1, 2, figsize=(13, 5))
    im0 = axes[0].imshow(avg_region, cmap='RdYlBu_r', extent=ext)
    axes[0].set_title(f'Average height map  (n={n})', fontweight='bold')
    axes[0].set_xlabel('x (µm)'); axes[0].set_ylabel('y (µm)')
    plt.colorbar(im0, ax=axes[0], label='Height (µm)')

    im1 = axes[1].imshow(std_region * 1000, cmap='plasma', extent=ext)
    axes[1].set_title('Pixel-wise std dev across datasets (nm)', fontweight='bold')
    axes[1].set_xlabel('x (µm)'); axes[1].set_ylabel('y (µm)')
    plt.colorbar(im1, ax=axes[1], label='σ (nm)')

    plt.suptitle(f'Repeatability  |  Step = {mean_step:.1f} ± {std_step:.1f} nm',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'average_surface.png'),
                dpi=130, bbox_inches='tight')
    plt.close()

    # Average 3D
    save_3d_plot(avg_region, PX_UM,
                 title=f'Average 3D Surface  (n={n} datasets)',
                 filepath=os.path.join(OUTPUT_DIR, 'average_surface_3d.png'),
                 step_nm=mean_step)
    save_3d_plot_interactive(
        avg_region, PX_UM,
        title=f'Average 3D Surface  (n={n} datasets)',
        filepath=os.path.join(OUTPUT_DIR, 'average_surface_3d.html'),
        step_nm=mean_step
    )

    print("\nAll done.")


if __name__ == '__main__':
    main()