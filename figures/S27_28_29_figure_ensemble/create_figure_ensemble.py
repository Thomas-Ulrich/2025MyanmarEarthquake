import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm
import pandas as pd
import copy

from dynworkflow.plot_utils import plot_xy_panel

ps = 12
matplotlib.rcParams.update({"font.size": ps})
plt.rcParams["font.family"] = "sans"
matplotlib.rc("xtick", labelsize=ps)
matplotlib.rc("ytick", labelsize=ps)


df = pd.read_pickle("compiled_results.pkl")

if "Gc" not in df.columns:
    print("reading Gc from Gc.csv")
    gofa = pd.read_csv("Gc.csv", sep=",")
    gofa["sim_id"] = gofa["faultfn"].str.extract(r"dyn[/_-]([^_]+)_")[0].astype(int)
    gofa = gofa[["Gc", "sim_id"]]
    df = pd.merge(df, gofa, on="sim_id", how="left")
if "sigman" in df.columns:
    dim_var_x = {"col": "sigman", "label": r"$\sigma_n$"}
elif "R" in df.columns:
    dim_var_x = {"col": "R", "label": r"$R_\mathrm{u}$"}
else:
    raise ValueError("structure of df not understood")

print(df)

for B in df["B"].unique():
    fig, ax = plt.subplots(2, 2, figsize=(0.7 * 12, 0.7 * 8), dpi=80)

    dim_vars_0 = {
        "x": dim_var_x,
        "y": {"col": "C", "label": "C"},
        "z": {"col": "B", "label": "B"},
    }

    for i in range(2):
        for j in range(2):
            dim_vars = copy.deepcopy(dim_vars_0)
            dim_vars["x"]["label"] = None if i == 0 else dim_vars_0["x"]["label"]
            dim_vars["y"]["label"] = None if j > 0 else dim_vars_0["y"]["label"]
            contour_lines = None
            if (i, j) == (0, 0):
                dim_vars["v"] = {"col": "duration", "label": "Duration (s)"}
                contour_lines = [85, 90, 100, 150, 170]
            elif (i, j) == (0, 1):
                dim_vars["v"] = {"col": "Mw", "label": "Mw"}
            elif (i, j) == (1, 0):
                dim_vars["v"] = {
                    "col": "area_max_R",
                    "label": "Fault area with R=0.97 (km²)",
                }
                dim_vars["v"] = {
                    "col": "Gc",
                    "label": "Fracture energy (MJ/m²)",
                }
                contour_lines = [0.5, 1, 1.5]

            elif (i, j) == (1, 1):
                dim_vars["v"] = {"col": "combined_gof", "label": "Combined GOF"}
            plot_xy_panel(
                fig,
                ax[i, j],
                df,
                dim_vars,
                val_z=B,
                cmap=cm.cmaps["acton_r"],
                contour_lines=contour_lines,
            )
            if B == 0.95:
                ax[i, j].scatter([0.95], [0.15], c="g", marker="x")

    ax[0, 0].set_title(f"a. B={B}", fontweight="bold")
    ax[0, 1].set_title("b.", fontweight="bold")
    ax[1, 0].set_title("c.", fontweight="bold")
    ax[1, 1].set_title("d.", fontweight="bold")
    ext = "pdf" if B != 0.95 else "svg"
    fn = f"figure_4panelsB{B}.{ext}"
    plt.savefig(fn)
    print(f"done writing {fn}")
