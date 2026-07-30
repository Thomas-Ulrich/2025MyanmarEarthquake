import argparse
import os

# --- CARTOPY IMPORTS ---
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pylab as plt
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seissolxdmf
import trimesh
from pyproj import Transformer
from scipy.spatial import cKDTree


class seissolxdmfExtended(seissolxdmf.seissolxdmf):
    def compute_centers(self):
        """Compute 3D cell centers for SeisSol mesh elements."""
        xyz = self.ReadGeometry()
        connect = self.ReadConnect()
        return (xyz[connect[:, 0]] + xyz[connect[:, 1]] + xyz[connect[:, 2]]) / 3.0


def get_fault_trace():
    """Extract top boundary fault trace nodes from 3D fault mesh."""
    fn = args.fault[0]
    sx = seissolxdmf.seissolxdmf(fn)
    geom = sx.ReadGeometry()
    connect = sx.ReadConnect()
    mesh = trimesh.Trimesh(geom, connect)

    # Extract boundary edges
    unique_edges = mesh.edges[
        trimesh.grouping.group_rows(mesh.edges_sorted, require_count=2)
    ]
    unique_edges = unique_edges[:, :, 1]
    ids_external_nodes = np.unique(unique_edges.flatten())

    nodes = mesh.vertices[ids_external_nodes, :]
    nodes = nodes[nodes[:, 2] > 0]
    nodes = nodes[nodes[:, 1].argsort()]

    # Filter near-vertical boundary edges to isolate upper surface trace
    grad = np.gradient(nodes, axis=0)
    grad = grad / np.linalg.norm(grad, axis=1)[:, None]

    ids_top_trace = np.where(np.abs(grad[:, 2]) < 0.8)[0]
    nodes = nodes[ids_top_trace]
    return nodes


# --- ARGUMENT PARSING ---
parser = argparse.ArgumentParser(description="Extract slip profile along fault trace.")
parser.add_argument("--fault", nargs="+", help="Fault XDMF file names", required=True)
parser.add_argument(
    "--arrays",
    nargs="+",
    help="array used for plotting",
    default=["Australia"],
    choices=["Australia", "Europe", "Alaska"],
)
parser.add_argument(
    "--downsample", nargs=1, help="Take one node every n", default=5, type=int
)
args = parser.parse_args()
target_keys = args.arrays

# --- GLOBAL STYLING & PROJECTIONS ---
plt.rc("font", family="FreeSans", size=12)

myproj = "+proj=tmerc +datum=WGS84 +k=0.9996 +lon_0=95.92 +lat_0=22.00"
transformer = Transformer.from_crs("epsg:4326", myproj, always_xy=True)
transformeri = Transformer.from_crs(myproj, "epsg:4326", always_xy=True)

# --- FAULT TRACE & HYPOCENTER SETUP ---
trace_nodes = get_fault_trace()[:: args.downsample]
_, trace_lats = transformeri.transform(trace_nodes[:, 0], trace_nodes[:, 1])

# Calculate cumulative distance along raw trace (km)
seg_lengths = np.linalg.norm(np.diff(trace_nodes[:, :2], axis=0), axis=1)
cum_dist = np.insert(np.cumsum(seg_lengths), 0, 0.0) / 1000.0

# Define hypocenter (lon, lat) and convert to trace distance origin (0 km)
hypo_lon, hypo_lat = 96.001, 21.983
hx, hy = transformer.transform(hypo_lon, hypo_lat)
hypo_idx = np.argmin(np.linalg.norm(trace_nodes[:, :2] - np.array([hx, hy]), axis=1))

dist_along_trace = cum_dist - cum_dist[hypo_idx]

# Monotonic latitude mapping for 1D spatial interpolation
sort_idx = np.argsort(trace_lats)
trace_lats_sorted = trace_lats[sort_idx]
dist_sorted = dist_along_trace[sort_idx]

# --- PLOT INITIALIZATION ---
fig, ax = plt.subplots(1, 1, figsize=(0.955 * 8, 0.955 * 6), sharey=True)
ax.set_xlabel("Rupture time (s)")
ax.set_ylabel("Distance along fault from epicenter (km)")
ax.get_xaxis().tick_bottom()
ax.get_yaxis().tick_left()

lw = 1.5

# --- SEISSOL MODEL PROCESSING ---
for i, fn in enumerate(args.fault):
    sx = seissolxdmfExtended(fn)
    fault_centers = sx.compute_centers()  # (N, 3) projected coordinates

    # KDTree nearest-neighbor search for cell mapping
    tree = cKDTree(trace_nodes[:, :2])
    _, nearest_indices = tree.query(fault_centers[:, :2])
    fault_centers_dist = dist_along_trace[nearest_indices]

    idt = sx.ReadNdt() - 1
    RT = np.abs(sx.ReadData("RT", idt))
    ASl = np.abs(sx.ReadData("ASl", idt))

    valid_mask = (RT > 0) & (ASl > 0.5)
    filtered_dists = fault_centers_dist[valid_mask]
    filtered_RT = RT[valid_mask]

    bin_width = 4.0  # Width of each spatial bin along trace in km
    bin_edges = np.arange(
        np.floor(dist_along_trace.min()),
        np.ceil(dist_along_trace.max()) + bin_width,
        bin_width,
    )
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # Assign each element to a distance bin
    bin_indices = np.digitize(filtered_dists, bin_edges) - 1

    RT_med = np.full_like(bin_centers, np.nan, dtype=np.float64)
    RTm2sigma = np.full_like(bin_centers, np.nan, dtype=np.float64)
    RTp2sigma = np.full_like(bin_centers, np.nan, dtype=np.float64)

    df = pd.DataFrame({"bin": bin_indices, "RT": filtered_RT})
    grouped = df.groupby("bin")["RT"]

    for bin_idx, group in grouped:
        if 0 <= bin_idx < len(bin_centers):
            vals = group.values
            # Ensure at least 5 mesh elements exist per bin for stable statistics
            if len(vals) >= 5:
                RT_med[bin_idx] = np.nanmedian(vals)
                RTm2sigma[bin_idx] = np.nanpercentile(vals, 5)
                RTp2sigma[bin_idx] = np.nanpercentile(vals, 95)

    # Filter out NaNs for smooth line rendering
    valid_med = np.isfinite(RT_med)
    valid_ci = np.isfinite(RTm2sigma) & np.isfinite(RTp2sigma)

    label_med = "Rupture time median" if i == 0 else None
    label_interval = "Rupture time 5-95% interval" if i == 0 else None

    ax.plot(
        RT_med[valid_med],
        bin_centers[valid_med],
        color="royalblue",
        linewidth=lw * (1 + 0.5 * i),
        label=label_med,
        zorder=2,
    )
    ax.plot(
        RTm2sigma[valid_ci],
        bin_centers[valid_ci],
        color="royalblue",
        linewidth=lw * (1 + 0.5 * i),
        linestyle=":",
        label=label_interval,
        zorder=2,
    )
    ax.plot(
        RTp2sigma[valid_ci],
        bin_centers[valid_ci],
        color="royalblue",
        linewidth=lw * (1 + 0.5 * i),
        linestyle=":",
        zorder=2,
    )


# 1. Configuration for each dataset (file path, marker style, color, label, etc.)
bp_datasets = {
    "Australia": {
        "file": "../Myanmar_Dynamic/data_fig4_ensemble/back_projection_0.02au.txt",
        "marker": "D",  # Diamond
        "cmap": "Reds",
        "edgecolor": "darkred",
    },
    "Alaska": {
        "file": "../Myanmar_Dynamic/data_fig4_ensemble/back_projection_0.02ak.txt",
        "marker": "^",  # Triangle
        "cmap": "Greens",
        "edgecolor": "darkgreen",
    },
    "Europe": {
        "file": "../Myanmar_Dynamic/data_fig4_ensemble/back_projection_0.02eu.txt",
        "marker": "s",  # Square
        "cmap": "Blues",
        "edgecolor": "darkblue",
    },
}

# Base and maximum area for marker scaling
s_min, s_max = 30.0, 150.0

# 2. Iterate through each dataset and plot if file exists
for label, config in bp_datasets.items():
    if label not in target_keys:
        continue
    filepath = config["file"]

    if os.path.exists(filepath):
        bp = np.loadtxt(filepath, skiprows=1)
        bp_lats = bp[:, 0]
        bp_times = bp[:, 2]
        bp_energy = bp[:, 4]

        # Avoid divide-by-zero if min == max
        e_min, e_max = np.min(bp_energy), np.max(bp_energy)
        if e_max > e_min:
            marker_sizes = s_min + (bp_energy - e_min) / (e_max - e_min) * (
                s_max - s_min
            )
        else:
            marker_sizes = np.full_like(bp_energy, (s_min + s_max) / 2.0)

        # Map latitudes to distance along the fault/trace
        bp_dist_along_trace = np.interp(bp_lats, trace_lats_sorted, dist_sorted)

        ax.scatter(
            bp_times,
            bp_dist_along_trace,
            c=bp_times,
            cmap=config["cmap"],
            vmin=0,
            vmax=80,
            marker=config["marker"],
            s=marker_sizes,
            edgecolor=config["edgecolor"],
            linewidth=0.8,
            label=label,
            zorder=3,
        )
    else:
        print(f"Warning: {filepath} not found, skipping {label} BP scatter plot.")

# --- NPW MARKER ---
d_NPW = np.interp(19.78, trace_lats_sorted, dist_sorted)
ax.plot(50, d_NPW, "o", color="black", markersize=7, zorder=4)

ytext_offset = 10.0

ax.text(
    50,
    d_NPW - ytext_offset,  # Offset 15 km below marker
    "NPW",
    color="black",
    fontsize=12,
    ha="center",
    va="top",
    zorder=4,
)

# --- CONSTANT VELOCITY REFERENCE LINES ---
# Velocity vectors: (speed_km_s, max_time_s)
neg_velocities = [(3.0, 60.0), (4.0, 85.0), (5.0, 85.0), (6.0, 70.0)]
pos_velocities = [(1.0, 50.0), (2.0, 38.0), (3.0, 30.0)]

# Plot Positive Distance Lines (Forward along trace)
for v, t_max in pos_velocities:
    t_vec = np.linspace(0, t_max, 100)
    d_vec = v * t_vec
    ax.plot(
        t_vec, d_vec, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, zorder=1
    )
    ax.text(
        t_max,
        d_vec[-1],
        f" {v:g} km/s",
        color="dimgray",
        fontsize=12,
        va="center",
        ha="left",
    )

# Plot Negative Distance Lines (Backward along trace)
for v, t_max in neg_velocities:
    t_vec = np.linspace(0, t_max, 100)
    d_vec = -v * t_vec
    ax.plot(
        t_vec, d_vec, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, zorder=1
    )
    ax.text(
        t_max,
        d_vec[-1],
        f" {v:g} km/s",
        color="dimgray",
        fontsize=12,
        va="center",
        ha="left",
    )

# --- SAVE OUTPUT ---
ax.legend(loc="lower left")

if not os.path.exists("output"):
    os.makedirs("output")
fn = "output/RT_median_along_strike.svg"
plt.savefig(fn, dpi=200, bbox_inches="tight")
print(f"done writing {fn}")
# plt.show()

# ==============================================================================
# FIGURE 2: GEOGRAPHIC MAP VIEWS WITH CARTOPY (1 MAP PER ARRAY)
# ==============================================================================
proj = ccrs.PlateCarree()

# Convert fault trace nodes from projected meters back to Longitude / Latitude
trace_lons, trace_lats_all = transformeri.transform(
    trace_nodes[:, 0], trace_nodes[:, 1]
)

# Base and maximum area for marker scaling
s_min, s_max = 30.0, 150.0

# Generate an individual Cartopy map for each array dataset
for label, config in bp_datasets.items():
    if label not in target_keys:
        continue
    filepath = config["file"]

    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found, skipping map for {label}.")
        continue

    # Load array data
    bp = np.loadtxt(filepath, skiprows=1)
    bp_lats = bp[:, 0]
    bp_times = bp[:, 2]
    bp_energy = bp[:, 4]

    # Normalize energy to scale marker sizes
    e_min, e_max = np.min(bp_energy), np.max(bp_energy)
    if e_max > e_min:
        marker_sizes = s_min + (bp_energy - e_min) / (e_max - e_min) * (s_max - s_min)
    else:
        marker_sizes = np.full_like(bp_energy, (s_min + s_max) / 2.0)

    # Map latitudes to longitudes along fault trace
    bp_lons = np.interp(bp_lats, trace_lats_sorted, trace_lons[sort_idx])

    # Create standalone Cartopy map figure
    fig, ax = plt.subplots(figsize=(6, 4.2), subplot_kw={"projection": proj})

    # 1. Fault Trace
    ax.plot(
        trace_lons,
        trace_lats_all,
        color="black",
        linewidth=2.5,
        label="Fault Trace",
        transform=proj,
        zorder=4,
    )

    # 2. Back-projection Scatter
    sc = ax.scatter(
        bp_lons,
        bp_lats,
        c=bp_times,
        cmap=config["cmap"],
        vmin=0,
        vmax=80,
        marker=config["marker"],
        s=marker_sizes,
        edgecolor=config["edgecolor"],
        linewidth=0.8,
        label=f"{label} Array",
        transform=proj,
        zorder=5,
    )

    # 3. Hypocenter (Star)
    ax.plot(
        hypo_lon,
        hypo_lat,
        marker="*",
        markersize=16,
        color="gold",
        markeredgecolor="black",
        markeredgewidth=1.2,
        label="Hypocenter",
        transform=proj,
        zorder=6,
    )

    # 4. Extent and Gridlines
    min_lon = trace_lons.min() - 0.7
    max_lon = max(trace_lons.max() + 0.5, 97.4)
    min_lat = trace_lats_all.min() - 0.7
    max_lat = trace_lats_all.max() + 0.7
    ax.set_extent([min_lon, max_lon, min_lat, max_lat], crs=proj)

    gl = ax.gridlines(
        crs=proj,
        draw_labels=True,
        linewidth=1.0,
        color="gray",
        alpha=0.6,
        linestyle="--",
        zorder=3,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.MultipleLocator(1.0)
    gl.ylocator = mticker.MultipleLocator(1.0)
    gl.xformatter = mticker.FuncFormatter(
        lambda x, pos: f"{abs(x):g}°{'E' if x >= 0 else 'W'}"
    )
    gl.yformatter = mticker.FuncFormatter(
        lambda y, pos: f"{abs(y):g}°{'N' if y >= 0 else 'S'}"
    )

    # 5. Colorbar & Styling
    cbar = fig.colorbar(sc, ax=ax, pad=0.03, shrink=0.7)
    if len(target_keys) == 1:
        cbar.set_label("Time relative to origin (s)")
    if len(target_keys) == 3:
        ax.set_title(label, fontsize=12, pad=10)

    # Save output for each array individually
    if not os.path.exists("output"):
        os.makedirs("output")

    fn_map = f"output/BP_map_{label.lower()}.svg"
    fig.savefig(fn_map, dpi=200, bbox_inches="tight")
    plt.close(fig)  # Close figure to clear memory
    print(f"done writing {fn_map}")
