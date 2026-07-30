import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib

ps = 14
matplotlib.rcParams.update(
    {
        "font.size": ps,
        "axes.titlesize": ps,
        "axes.labelsize": ps,
        "xtick.labelsize": ps,
        "ytick.labelsize": ps,
        "font.family": "sans-serif",
    }
)

# --- Define the Elements ---

# For titles, we use an empty handle and a specific marker to identify them later
cmb_title = Line2D([], [], color="none", label="Central Myanmar Basin")
cmb_lines = [
    Line2D([0], [0], color="blue", linestyle="-", label="P-wave Velocity (km/s)"),
    Line2D([0], [0], color="blue", linestyle=":", label="S-wave Velocity (km/s)"),
]

st_title = Line2D([], [], color="none", label="Shan-Thai Block")
st_lines = [
    Line2D(
        [0], [0], color="springgreen", linestyle="-", label="P-wave Velocity (km/s)"
    ),
    Line2D(
        [0], [0], color="springgreen", linestyle=":", label="S-wave Velocity (km/s)"
    ),
]

other_lines = [
    Line2D([0], [0], color="red", linestyle="-", label="Density (g/cm³)"),
    Line2D([0], [0], color="black", linestyle="-", label="Reference Model"),
]

# Flatten the list
all_handles = [cmb_title] + cmb_lines + [st_title] + st_lines + other_lines

# --- Plotting ---

fig, ax = plt.subplots(figsize=(5, 4))
ax.axis("off")

# We use a trick: handles for titles will have 0 length
# but the legend overall needs a handlelength for the actual lines.
leg = ax.legend(
    handles=all_handles,
    loc="center",
    frameon=False,
    handlelength=1.8,
    labelspacing=0.3,
    handletextpad=0.8,
    borderpad=0,
)

# --- Alignment Fix ---
# We manually shift the title text objects to the left
# so they align with the start of the lines (the handles)
for item in leg.get_texts():
    if item.get_text() in ["Central Myanmar Basin", "Shan-Thai Block"]:
        # Shift text left by roughly the width of the handle
        item.set_ha("left")
        item.set_position((-35, 0))  # Adjust -35 if font/size changes

fnout = "legend.svg"
plt.tight_layout(pad=0)
plt.savefig(fnout, bbox_inches="tight")
print(f"done generating {fnout}")
plt.show()
