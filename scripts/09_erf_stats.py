import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from pathlib import Path

from params import (
    fnames,
    L_FREQ,
    H_FREQ,
    FILT_METHOD
)

EVOKED_TIMERANGES = [(0.132, 0.312), (0.324, 0.512)]
EVOKED_SENSORS = [
    ["MEG2511", "MEG2521", "MEG2531", "MEG2541",
    "MEG2321", "MEG2331", "MEG2341", "MEG2431"],
    ["MEG0821", "MEG1011", "MEG1021", "MEG1031",
    "MEG1041", "MEG1111", "MEG1241", "MEG0721",]
]


def group_stats(window_means, groups, pas_conds):
    if len(pas_conds) != 2:
        raise ValueError("Paired t-test requires exactly two PAS conditions.")

    results = {}
    for group in groups:
        d1 = np.asarray(window_means[group][pas_conds[0]], dtype=float)
        d2 = np.asarray(window_means[group][pas_conds[1]], dtype=float)
        t_stat, p_val = ttest_rel(d1, d2)
        df = len(d1) - 1
        results[group] = {"t": t_stat, "df": df, "p": p_val}

        print(
            f"[{group}] {pas_conds[0]} vs {pas_conds[1]}: "
            f"t({df}) = {t_stat:.3f}, p = {p_val:.5f}, "
            f"mean diff = {(d1 - d2).mean():.4g}"
        )

    return results


def add_bracket(ax, x1, x2, y, h, text, color="black"):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, linewidth=1.0)
    ax.text(
        (x1 + x2) / 2,
        y + h,
        text,
        ha="center",
        va="bottom",
        fontsize=9,
        color=color,
    )


def plot_results(
    evokeds,
    window_means,
    stats_res,
    tmin_stats,
    tmax_stats,
    picks,
    savepath=None,
):
    colours = ["steelblue", "goldenrod"]
    linestyles = ["-", ":"]
    groups = list(evokeds.keys())
    pas_conds = list(evokeds[groups[0]].keys())

    fig = plt.figure(figsize=(12, 8), dpi=300)
    gs = fig.add_gridspec(2, 4)
    ax_g1 = fig.add_subplot(gs[0, 0:2])
    ax_g2 = fig.add_subplot(gs[0, 2:4], sharey=ax_g1)
    ax_erfs = [ax_g1, ax_g2]
    ax_amp = fig.add_subplot(gs[1, 0:3])
    ax_topo = fig.add_subplot(gs[1, 3])

    for i, (ax, group) in enumerate(zip(ax_erfs, groups)):
        color = colours[i % len(colours)]
        ax.axvspan(tmin_stats, tmax_stats, color="grey", alpha=0.2)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)

        for j, pas in enumerate(pas_conds):
            cond_evokeds = evokeds[group][pas]
            times = cond_evokeds[0].times
            data = np.stack([
                evoked.get_data(picks=picks)
                for evoked in cond_evokeds
            ])
            grandaverage_evoked = data.mean(axis=(0, 1))

            ax.plot(
                times,
                grandaverage_evoked,
                label=pas.replace("response_", ""),
                color=color,
                linestyle=linestyles[j % len(linestyles)],
            )

        ax.set(xlabel="Time (s)", title=group)
        ax.legend(frameon=False)

    ax_g1.set_ylabel("Amplitude")

    xticks = []
    xticklabels = []
    group_xs = {}
    pair_gap = 0.6
    group_gap = 1.6
    all_vals = []

    for i, group in enumerate(groups):
        color = colours[i % len(colours)]
        xs = [i * group_gap + j * pair_gap for j in range(len(pas_conds))]
        group_xs[group] = xs
        vals_by_pas = [window_means[group][pas] for pas in pas_conds]

        for sub_vals in zip(*vals_by_pas):
            ax_amp.plot(xs, sub_vals, color=color, alpha=0.35, linewidth=0.9)

        for j, (pas, x, vals) in enumerate(zip(pas_conds, xs, vals_by_pas)):
            all_vals.extend(vals)
            ax_amp.scatter(
                np.full(len(vals), x),
                vals,
                facecolors=color if j == 0 else "none",
                edgecolors=color,
                linewidths=1.2,
                zorder=3,
            )
            ax_amp.hlines(
                np.mean(vals),
                x - 0.14,
                x + 0.14,
                color=color,
                linestyle=linestyles[j % len(linestyles)],
                linewidth=2,
                zorder=4,
            )
            xticks.append(x)
            xticklabels.append(f"{group}\n{pas.replace('response_', '')}")

    y_min, y_max = min(all_vals), max(all_vals)
    y_span = y_max - y_min if y_max > y_min else 1.0
    h = 0.03 * y_span
    y_bracket = y_max + 0.08 * y_span

    ax_amp.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax_amp.set(
        xticks=xticks,
        xticklabels=xticklabels,
        xlim=(xticks[0] - 0.4, xticks[-1] + 0.4),
        ylim=(y_min - 0.08 * y_span, y_bracket + 0.16 * y_span),
        ylabel="Mean Amplitude",
        title=f"Mean amplitude: {tmin_stats:.3f}–{tmax_stats:.3f} s",
    )

    info = evokeds[groups[0]][pas_conds[0]][0].info.copy()
    info["bads"] = []

    mne.viz.plot_sensors(
        info,
        kind="topomap",
        ch_type="mag",
        axes=ax_topo,
        show_names=False,
        pointsize=0.2,
        show=False,
    )

    selected_info = mne.pick_info(
        info,
        mne.pick_channels(info["ch_names"], include=picks),
    )

    mne.viz.plot_sensors(
        selected_info,
        kind="topomap",
        ch_type="mag",
        axes=ax_topo,
        show_names=False,
        pointsize=10,
        show=False,
    )

    ax_topo.set_title("Sensors", fontsize=10)

    for ax in (*ax_erfs, ax_amp):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(f"Grand-average ERF ({', '.join(picks)})", fontsize=12)
    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, (*ax_erfs, ax_amp, ax_topo)


if __name__ == "__main__":
    figure_path = Path(fnames.figures)
    figure_path.mkdir(exist_ok=True, parents=True)

    pas_conds = ["response_PAS_1", "response_PAS_2"]
    blindsight = {
        "blindsight": ["0195", "0189", "0188", "0190"],
        "non_blindsight": ["0192", "0193", "0194", "0191"],
    }

    evokeds = {group: {pas: [] for pas in pas_conds} for group in blindsight}
    window_means = {group: {pas: [] for pas in pas_conds} for group in blindsight}

    for group, subjects in blindsight.items():
        for pas in pas_conds:
            for subject in subjects:
                evoked_path = fnames.sub_filtered_ica_evoked(
                    subject=subject,
                    l_freq=L_FREQ,
                    h_freq=H_FREQ,
                    method=FILT_METHOD,
                    cond=pas,
                )
                evoked = mne.read_evokeds(evoked_path)
                evokeds[group][pas].extend(evoked)


for i, (time, sensors) in enumerate(zip(EVOKED_TIMERANGES, EVOKED_SENSORS)):
    tmin = time[0]
    tmax = time[1]

    window_means = {
        group: {
            pas: [
                ev.get_data(picks=sensors, tmin=tmin, tmax=tmax).mean()
                for ev in evokeds[group][pas]
            ]
            for pas in pas_conds
        }
        for group in blindsight
    }

    print(f"\n--- Analysis {i}: {tmin:.3f}–{tmax:.3f} s ({len(sensors)} sensors) ---")
    stats_res = group_stats(window_means, list(blindsight.keys()), pas_conds)

    plot_results(
        evokeds,
        window_means,
        stats_res,
        tmin,
        tmax,
        sensors,
        savepath=figure_path / f"evoked_analysis_results_{i}.png",
    )
