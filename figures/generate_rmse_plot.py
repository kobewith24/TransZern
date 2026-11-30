"""Render the paired per-mode errors in Figure 7 in the current directory."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    # Errors are stored in the model's coefficient order, with piston excluded.
    before = np.array([
        0.582998, 0.559814, 0.585051, 0.579081, 0.560913, 0.571441, 0.547922,
        0.556632, 0.563943, 0.581532, 0.579935, 0.569776, 0.595565, 0.561718,
    ])
    after = np.array([
        0.089770, 0.073027, 0.071666, 0.049031, 0.060328, 0.032012, 0.022485,
        0.020065, 0.027955, 0.082423, 0.044895, 0.029089, 0.048209, 0.078547,
    ])
    noll_order = np.array([2, 1, 4, 3, 5, 7, 8, 6, 9, 12, 13, 11, 14, 10]) - 1
    before, after = before[noll_order], after[noll_order]
    modes = [f"Z{i}" for i in range(2, 16)]
    mode_names = {
        "Z2": "X-Tilt", "Z3": "Y-Tilt", "Z4": "Defocus", "Z5": "Astig. 45°",
        "Z6": "Astig. 0°", "Z7": "Y-Coma", "Z8": "X-Coma", "Z11": "Spherical",
    }
    labels = [f"{mode}\n({mode_names[mode]})" if mode in mode_names else mode for mode in modes]
    x = np.arange(len(modes))

    # Compress only the interval from 0.15 to 0.45. Use the same mapping for
    # the ticks, data points, connectors, and means.
    ticks = np.array([0, .05, .10, .15, .45, .50, .55, .60, .65])
    positions = np.array([0, .05, .10, .15, .19, .24, .29, .34, .39])

    def axis_y(values):
        return np.interp(values, ticks, positions)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": .65, "axes.labelcolor": "#252A30",
        "xtick.color": "#33383C", "ytick.color": "#33383C",
    })
    amber, blue, spine = "#BD641F", "#2C61A0", "#3F4245"
    fig, ax = plt.subplots(figsize=(5.25, 2.90))
    fig.subplots_adjust(left=.108, right=.984, bottom=.235, top=.865)
    ax.set(xlim=(-.6, 13.6), ylim=(0, positions[-1]))
    ax.set_yticks(positions, [f"{v:.2f}" for v in ticks], fontsize=7.05)
    ax.set_xticks(x, labels, fontsize=7.05, rotation=43, ha="right",
                  rotation_mode="anchor", multialignment="center")
    ax.set_ylabel("Normalized RMSE", fontsize=8.5, labelpad=5)
    ax.tick_params(axis="y", length=2.7, width=.6, pad=3)
    ax.tick_params(axis="x", length=2.8, width=.6, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(spine)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E4E7", linewidth=.45)

    # A continuous zigzag on the left spine marks the change of scale.
    middle = (axis_y(.15) + axis_y(.45)) / 2
    ax.plot([0, 0, .0048, -.0048, .0048, 0, 0],
            [0, middle-.013, middle-.009, middle-.002, middle+.005, middle+.010, positions[-1]],
            transform=ax.get_yaxis_transform(), color=spine, lw=.85, clip_on=False,
            solid_joinstyle="miter", solid_capstyle="butt", zorder=5)

    ax.vlines(x, axis_y(after), axis_y(before), color="#C5C9CE", lw=.76, zorder=2)
    for values, color in [(before, amber), (after, blue)]:
        ax.axhline(axis_y(values.mean()), lw=.75, linestyle=(0, (4.0, 3.3)), color=color, zorder=2)
    ax.scatter(x, axis_y(before), marker="o", s=23, facecolor="white", edgecolor=amber, lw=1.1, zorder=4)
    ax.scatter(x, axis_y(after), marker="D", s=19, facecolor=blue, edgecolor=blue, lw=.55, zorder=4)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markeredgewidth=1.1,
               markeredgecolor=amber, markerfacecolor="white", markersize=5,
               label=f"Before correction (mean {before.mean():.3f})"),
        Line2D([], [], linestyle="none", marker="D", markeredgewidth=.5,
               markeredgecolor=blue, markerfacecolor=blue, markersize=4.6,
               label=f"After correction (mean {after.mean():.3f})"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.036), ncol=2,
              frameon=False, handlelength=1.0, handletextpad=.4, columnspacing=1.7,
              borderpad=0, fontsize=7.8)
    fig.savefig("fig07_rmse.pdf")
    fig.savefig("zernike_rmse_comparison.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
