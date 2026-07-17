import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib
ps = 14
matplotlib.rcParams.update(
    {
        "font.size": ps,  # base font size
        "axes.titlesize": ps,  # title font size
        "axes.labelsize": ps,  # x/y label size
        "xtick.labelsize": ps,
        "ytick.labelsize": ps,
        "font.family": "sans",
    }
)



def load_velocity_model(fn):
    # Read the data, skipping commented lines
    def fortran_float(s):
        return float(s.replace('d', 'e'))

    # Load the data manually to handle 'd' notation
    model_data = []
    with open(fn) as f:
        for line in f:
            if line.strip().startswith("#") or line.strip() == "":
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            depth = fortran_float(parts[1]) / 1000.0  # convert to km
            vp = fortran_float(parts[2]) / 1000.0     # convert to km/s
            vs = fortran_float(parts[3]) / 1000.0
            rho = fortran_float(parts[4]) / 1000.0    # convert to g/cm^3
            model_data.append((depth, vp, vs, rho))

    model_data = np.array(model_data)

    depth_top = model_data[:, 0]
    depth_bottom = np.append(depth_top[1:], depth_top[-1] + 0.1)  # Extend last layer by 0.1 km (adjust as needed)
    p_vel = model_data[:, 1]
    s_vel = model_data[:, 2]
    dens = model_data[:, 3]
    return {"depth_top": depth_top, "depth_bot": depth_bottom, "vp": p_vel, "vs": s_vel, "rho": dens}

def build_step_profile(values, depth_top, depth_bottom):
    x_step = []
    y_step = []
    for i in range(len(values)):
        x_step.extend([values[i], values[i]])
        y_step.extend([depth_top[i], depth_bottom[i]])
    return x_step, y_step


def plot_profile(ax, x, depth_top, depth_bottom, label, color, linestyle="-"):
    for i in range(len(depth_top)):
        ax.plot([x[i], x[i]], [depth_top[i], depth_bottom[i]], color=color, linestyle=linestyle)
    x_step, y_step = build_step_profile(x, depth_top, depth_bottom)
    ax.plot(x_step, y_step, color=color, linestyle = linestyle)

    ax.set_ylabel("Depth (km)")
    #ax.invert_yaxis()
    ax.set_xlabel(label)
    #ax.grid(True)


fig, axs = plt.subplots(1, 1, figsize=(3, 4.5), sharey=True)
axs.spines["top"].set_visible(False)
axs.spines["right"].set_visible(False)

axs.get_xaxis().tick_bottom()
axs.get_yaxis().tick_left()



axs = [axs]

# Load velocity model from file

lls = ['-', ":", "-"]
for k in range(3):
    fn = "velocity_model_Xiang_Xiaoyu2_ini.txt"
    vmodel = load_velocity_model(fn)
    ls = lls[k]

    bimat_fac = 0.1
    if k==0:
        factor = 1 - bimat_fac
        c = "blue"
    elif k==1:
        factor = 1
        c = "k"
    else:
        factor = 1 + bimat_fac
        c = "springgreen"

    #c="k" if k==1 else None
    #c = None
    
    plot_profile(axs[0], factor*vmodel["vp"], vmodel["depth_top"], vmodel["depth_bot"], "P-wave Velocity (km/s)", c if c else "blue", "-")
    plot_profile(axs[0], factor*vmodel["vs"], vmodel["depth_top"], vmodel["depth_bot"], "S-wave Velocity (km/s)", c if c else "green", ":")
    label= "Density (g/cm³)"
    plot_profile(axs[0], vmodel["rho"], vmodel["depth_top"], vmodel["depth_bot"], "", "red")
    #plot_profile(axs[2], vmodel["vp"] / vmodel["vs"], vmodel["depth_top"], vmodel["depth_bot"], "Vp/Vs", c if c else "red", ls)
    
for ax in axs:
    ax.invert_yaxis()



plt.ylim(bottom=15, top=0)
#fig.suptitle("Velocity Model Profile")
plt.tight_layout()
fnout = os.path.splitext(fn)[0] + ".svg"
plt.savefig(fnout)
print(f"done generating {fnout}")
plt.show()
