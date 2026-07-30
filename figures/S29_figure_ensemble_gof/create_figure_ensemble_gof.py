import pandas as pd

from dynworkflow.plot_utils import plot_combined_gof_plot, plot_moment_rates

df = pd.read_pickle("compiled_results.pkl")
df = df.rename(columns={"R": "Ru"})
Cname = "C"
print(df)

if not df.empty:
    keys_to_plot = [
        "gof_offsets",
        "gof_slip_rate",
        "gof_slip",
        "gof_body_wf",
        "gof_reg",
        "gof_MRF",
        "gof_surf_wf",
    ]
    nlines = 3
    preferred_model = {
        "B": df["B"].iloc[0],
        Cname: df[Cname].iloc[0],
        "Ru": df["Ru"].iloc[0],
    }
    preferred_model = {k: float(v) for k, v in preferred_model.items()}

    plot_combined_gof_plot(
        df, keys_to_plot, nlines, preferred_model, share_colorbar=False
    )
