import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from aerocapture import settings as S
from aerocapture.evolved_guidance import N_KNOTS, SPEED_FAST, SPEED_SLOW, TIME_END, TIME_START, gains
from aerocapture.scenarios import CONDITIONS, make_scenarios, nominal_scenario
from aerocapture.simulator import CAPTURED, NOMINAL_ATM, density
from experiments.capture_maps import ANGLE_ERRORS, DENSITY
from experiments.common import CLOSED_GA, METHODS, OPEN_GA, PC
from experiments.final_tests import file_name
from experiments.validate import corridor_edge

COLOR = {PC: "#257de0", CLOSED_GA: "#f47230", OPEN_GA: "#00b894"}
MARK = {PC: "o", CLOSED_GA: "s", OPEN_GA: "^"}
LINE = {PC: "-", CLOSED_GA: "--", OPEN_GA: ":"}
INK, GRAY = "#191919", "#666666"
LABELS = [c.capitalize().replace(" ", "\n").replace("-", "-\n") for c in CONDITIONS]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.constrained_layout.use": True})


def save(run, fig, name):
    if run.quick:
        fig.text(0.5, 0.5, "PRACTICE RUN", fontsize=44, color="#bbbbbb", alpha=0.45, ha="center", va="center", rotation=25)
    fig.savefig(run.figures / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name)


def validation(run):
    ours = (corridor_edge(0.0), corridor_edge(math.pi))
    nasa = (S.PUB_STEEP_DEG, S.PUB_SHALLOW_DEG)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for y, (name, edges) in enumerate((("This simulator", ours), ("NASA (Matz et al.)", nasa))):
        ax.barh(y, edges[1] - edges[0], left=edges[0], height=0.45, color="#257de0" if y == 0 else "#a9a9a9")
        ax.text(edges[0] - 0.03, y, f"{edges[0]:.2f}", ha="right", va="center")
        ax.text(edges[1] + 0.03, y, f"{edges[1]:.2f}", ha="left", va="center")
    ax.set_yticks([0, 1], ["This simulator", "NASA (Matz et al.)"])
    ax.set(xlim=(-13.5, -10.6), xlabel="Entry angle (degrees)", title="Entry corridor: simulator and published result")
    ax.grid(axis="y", visible=False)
    save(run, fig, "01_validation_corridor")


def atmospheres(run):
    alt = np.linspace(20e3, 80e3, 100)
    base = np.array([density(h, NOMINAL_ATM) for h in alt])
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True, sharex=True)
    for ax, condition, color in zip(axes, ("training-like", "dust storm"), ("#257de0", "#f47230")):
        for s in make_scenarios(40, 0, condition):
            ax.plot([density(h, s[1:6]) for h in alt] / base, alt / 1e3, color=color, lw=0.8, alpha=0.45)
        ax.axvline(1, color=INK, lw=1.5)
        ax.set(title=condition.capitalize(), xlabel="Density compared with nominal", xscale="log")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5x", "1x", "2x", "4x", "8x"])
        ax.minorticks_off()
    axes[0].set_ylabel("Altitude (km)")
    save(run, fig, "02_random_atmospheres")


def flight(run):
    fig, axes = plt.subplots(4, 1, figsize=(7, 9), sharex=True)
    for m in METHODS:
        t = run.fly_trace(m, nominal_scenario())
        for ax, y in zip(axes, (t[:, 1] / 1e3, t[:, 2] / 1e3, np.degrees(t[:, 4]), t[:, 5])):
            ax.plot(t[:, 0], y, color=COLOR[m], ls=LINE[m], lw=2, label=m)
    for ax, label in zip(axes, ("Altitude (km)", "Speed (km/s)", "Bank angle (deg)", "Load (Earth g)")):
        ax.set_ylabel(label)
    axes[0].set_title("One flight in the nominal atmosphere")
    axes[0].legend(ncol=3, fontsize=9, loc="upper center")
    axes[-1].set_xlabel("Time since entry (s)")
    save(run, fig, "03_nominal_flight")


def tuning(run):
    d = run.read("tuning/all_trials.csv", "tune").sort_values("score").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(d.index + 1, d.score, s=36, color="#a9a9a9", label="Other trials")
    first = d[d.trial == 0]
    ax.scatter(first.index + 1, first.score, s=70, marker="D", color=INK, label="Starting settings")
    best = d.loc[[d.final_score.idxmin()]]
    ax.scatter(best.index + 1, best.score, s=90, color=COLOR[PC], label="Chosen settings")
    ax.set(yscale="log", xlabel="Trial, best to worst", ylabel="Worst-5% score (m/s)", title="Tuning the predictor-corrector")
    ax.legend()
    save(run, fig, "04_tuning")


def training(run):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, name, m in zip(axes, ("closed", "open"), (CLOSED_GA, OPEN_GA)):
        for law, style in zip(run.laws(name), ("-", "--", ":")):
            h = run.read(f"training/history_{name}_run{law['run']}.csv", "train")
            ax.plot(h.generation, h.best, color=COLOR[m], ls=style, lw=1.6, label=f"Run {law['run']}")
        ax.set(title=m, xlabel="Generation", yscale="log")
        ax.legend()
    axes[0].set_ylabel("Best score in each generation (m/s)")
    save(run, fig, "05_training_progress")


def evolved_schedules(run):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    speed = np.linspace(SPEED_FAST, SPEED_SLOW, N_KNOTS) / 1e3
    seconds = np.linspace(TIME_START, TIME_END, N_KNOTS)
    for ax, name, m, x, label in ((axes[0], "closed", CLOSED_GA, speed, "Speed (km/s)"),
                                  (axes[1], "open", OPEN_GA, seconds, "Time since entry (s)")):
        for law, style in zip(run.laws(name), ("-", "--", ":")):
            ax.plot(x, law["genes"][:N_KNOTS], color=COLOR[m], ls=style, marker="o", ms=5, label=f"Run {law['run']}")
        ax.set(title=m, xlabel=label)
        ax.legend()
    axes[0].invert_xaxis()
    axes[0].set_ylabel("Scheduled bank angle (deg)")
    save(run, fig, "06_evolved_schedules")


def dots(run, column, ylabel, title, name, low=None, high=None, log=False):
    d = run.read("tests/summary.csv", "test")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate(METHODS):
        rows = d[d.method == m].set_index("condition").loc[CONDITIONS]
        x = np.arange(len(CONDITIONS)) + (i - 1) * 0.2
        y = rows[column].to_numpy()
        error = [y - rows[low], rows[high] - y] if low else None
        ax.errorbar(x, y, yerr=error, fmt=MARK[m], ms=8, color=COLOR[m], capsize=3, label=m)
    ax.set_xticks(range(len(CONDITIONS)), LABELS)
    ax.set(ylabel=ylabel, title=title)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(run, fig, name)


def advantage(run):
    d = run.read("tests/closed_loop_advantage.csv", "test")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(d))[::-1]
    ax.errorbar(d.advantage, y, xerr=[d.advantage - d.low, d.high - d.advantage], fmt="s", ms=8, color=COLOR[CLOSED_GA], capsize=4)
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_yticks(y, [c.capitalize() for c in d.condition])
    ax.set(xlabel="Worst-5% delta-v saved by the closed-loop GA (m/s)\nleft of 0: predictor-corrector better      right of 0: closed-loop GA better",
           title="Closed-loop GA compared with the predictor-corrector")
    ax.grid(axis="y", visible=False)
    save(run, fig, "09_closed_loop_advantage")


def tails(run):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True, sharex=True)
    for ax, condition in zip(axes.flat, CONDITIONS):
        for m in METHODS:
            d = run.read(file_name(condition, m), "test")
            dv = np.sort(np.where(d.status == CAPTURED, d.delta_v, S.FAILURE_DELTA_V))
            ax.plot(dv, 100 * (1 - np.arange(len(dv)) / len(dv)), color=COLOR[m], ls=LINE[m], lw=2, label=m)
        ax.axhline(5, color=GRAY, lw=1)
        ax.set(title=condition.capitalize(), xscale="log", yscale="log")
    axes[0, 0].set_ylabel("Flights at or above this cost (%)")
    axes[1, 0].set_ylabel("Flights at or above this cost (%)")
    for ax in axes[1]:
        ax.set_xlabel("Delta-v (m/s)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3,
               title=f"Gray line: worst 5%. Failures count as {S.FAILURE_DELTA_V:.0f} m/s.")
    save(run, fig, "10_worst_case_tails")


def density_effect(run):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, m in zip(axes, METHODS):
        d = run.read(file_name("training-like", m), "test")
        good, bad = d[d.status == CAPTURED], d[d.status != CAPTURED]
        ax.scatter(good.density_multiplier, good.delta_v, s=5, alpha=0.3, color=COLOR[m], rasterized=True)
        ax.scatter(bad.density_multiplier, np.full(len(bad), S.FAILURE_DELTA_V), s=22, marker="x", color=INK)
        ax.set(title=m, xlabel="Density multiplier", yscale="log")
    axes[0].set_ylabel("Delta-v (m/s), x = failed")
    save(run, fig, "11_effect_of_density")


def maps(run):
    d = run.read("maps/grid.csv", "maps")
    n = int(round(math.sqrt(len(d))))
    colors = ["#d9d9d9", "#d03b3b", "#f6d36b", "#0a7d1e"]
    names = ["No method could capture", "Failed", "Captured, off target", f"Captured within {S.MAP_TOLERANCE_KM:.0f} km"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    for ax, m in zip(axes, METHODS):
        ax.imshow(d[m].to_numpy().reshape(n, n), origin="lower", aspect="auto", extent=(*ANGLE_ERRORS, *DENSITY),
                  cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(-0.5, 4), 4), interpolation="nearest")
        ax.set(title=m, xlabel="Entry angle error (deg)")
        ax.grid(False)
    axes[0].set_ylabel("Density multiplier")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, names)], loc="outside lower center", ncol=4)
    save(run, fig, "12_capture_maps")


def map_area(run):
    d = run.read("maps/area.csv", "maps").set_index("method").loc[METHODS]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(3)[::-1]
    ax.barh(y, d.on_target_pct, height=0.5, color=[COLOR[m] for m in METHODS])
    for yy, value in zip(y, d.on_target_pct):
        ax.text(value + 1, yy, f"{value:.1f}%", va="center")
    ax.set_yticks(y, METHODS)
    ax.set(xlim=(0, 112), xlabel="Share of the possible area (%)", title="Captured on target across the map")
    ax.grid(axis="y", visible=False)
    save(run, fig, "13_capture_map_area")


def computing(run):
    d = run.read("timing/timing.csv", "timing").set_index("method").loc[METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    y = np.arange(3)[::-1]
    for ax, values, unit, title in ((axes[0], d.ms_per_step, "ms", "Time per guidance step"),
                                    (axes[1], d.preparation_seconds / 60, "min", "Time to prepare each method")):
        ax.hlines(y, values.min() / 3, values, color="#cccccc", lw=2)
        for yy, m, value in zip(y, METHODS, values):
            ax.plot(value, yy, MARK[m], ms=10, color=COLOR[m])
            ax.annotate(f"{np.format_float_positional(value, 3, fractional=False, trim='-')} {unit}", (value, yy), xytext=(9, 0), textcoords="offset points", va="center")
        ax.set(xscale="log", title=title, xlabel=f"{'Milliseconds' if unit == 'ms' else 'Minutes'} (log scale)",
               xlim=(values.min() / 3, values.max() * 12), ylim=(-0.5, 2.5))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, METHODS)
    save(run, fig, "14_computing_cost")


def repeat_runs(run):
    d = run.read("tests/every_training_run.csv", "test")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate((CLOSED_GA, OPEN_GA)):
        for j, c in enumerate(CONDITIONS):
            y = d[(d.method == m) & (d.condition == c)].worst5_delta_v
            ax.scatter(np.full(len(y), j + (i - 0.5) * 0.24), y, s=50, marker=MARK[m], color=COLOR[m],
                       edgecolor="white", label=m if j == 0 else None)
    ax.set_xticks(range(len(CONDITIONS)), LABELS)
    ax.set(yscale="log", ylabel="Worst-5% delta-v (m/s)", title="Every training run, tested separately")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(run, fig, "16_repeat_training_runs")


def heat_and_load(run):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, column, label in zip(axes, ("peak_heat_W_cm2", "heat_load_kJ_cm2", "peak_g"),
                                 ("Peak heating (W/cm2)", "Total heat (kJ/cm2)", "Peak load (Earth g)")):
        for i, m in enumerate(METHODS):
            data = [run.read(file_name(c, m), "test")[column] for c in CONDITIONS]
            box = ax.boxplot(data, positions=np.arange(len(CONDITIONS)) + (i - 1) * 0.25, widths=0.18, whis=(0.5, 99.5),
                             showfliers=False, patch_artist=True, medianprops={"color": INK})
            for patch in box["boxes"]:
                patch.set(facecolor=COLOR[m], edgecolor=INK, linewidth=0.8)
        ax.set_xticks(range(len(CONDITIONS)), LABELS, fontsize=9)
        ax.set(ylabel=label, title=label.split(" (")[0])
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[Patch(color=COLOR[m], label=m) for m in METHODS], loc="outside lower center", ncol=3)
    save(run, fig, "15_heating_and_load")


def success(run):
    d = run.read("tests/summary.csv", "test")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    y = np.arange(len(CONDITIONS))[::-1]
    for ax, column, goal, label in ((axes[0], "capture_rate_pct", S.SUCCESS_CAPTURE_PCT, "Flights captured (%)"),
                                    (axes[1], "delta_v_p99", S.SUCCESS_DELTA_V_P99, "99th percentile delta-v (m/s)")):
        for i, m in enumerate(METHODS):
            ax.plot(d[d.method == m].set_index("condition").loc[CONDITIONS][column], y + (1 - i) * 0.2, MARK[m],
                    ms=8, color=COLOR[m], label=m)
        ax.axvline(goal, color=INK, lw=1.2, ls="--")
        ax.set(xlabel=label, title=f"Goal: {'at least' if column == 'capture_rate_pct' else 'at most'} {goal:g}")
        ax.grid(axis="y", visible=False)
    axes[1].set_xscale("log")
    axes[0].set_yticks(y, [c.capitalize() for c in CONDITIONS])
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3)
    save(run, fig, "17_success_goals")


def rolling(run):
    dots(run, "mean_roll_deg", "Average rolling per flight (deg)", "How much each method rolls the vehicle", "18_total_rolling")


def gain_plot(run):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    speed = np.linspace(SPEED_FAST, SPEED_SLOW, 50)
    for law, style in zip(run.laws("closed"), ("-", "--", ":")):
        values = np.array([gains(np.array(law["genes"]), (SPEED_FAST - v) / (SPEED_FAST - SPEED_SLOW)) for v in speed])
        for ax, k in zip(axes, (0, 1)):
            ax.plot(speed / 1e3, values[:, k], color=COLOR[CLOSED_GA], ls=style, lw=2, label=f"Run {law['run']}")
    for ax, title in zip(axes, ("KP: reaction to the error", "KD: reaction to its rate of change")):
        ax.set(title=title, xlabel="Speed (km/s)")
        ax.invert_xaxis()
        ax.legend()
    save(run, fig, "19_evolved_gains")


def strategy(run):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for m in METHODS:
        t = run.fly_trace(m, nominal_scenario())
        axes[0].plot(t[:, 2] / 1e3, t[:, 1] / 1e3, color=COLOR[m], ls=LINE[m], lw=2, label=m)
        axes[1].plot(t[:, 2] / 1e3, np.degrees(t[:, 4]), color=COLOR[m], ls=LINE[m], lw=2)
    axes[0].set(xlabel="Speed (km/s)", ylabel="Altitude (km)", title="Path through the atmosphere")
    axes[1].set(xlabel="Speed (km/s)", ylabel="Bank angle (deg)", title="Steering strategy")
    for ax in axes:
        ax.invert_xaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3)
    save(run, fig, "20_steering_strategy")


def main(run):
    validation(run)
    atmospheres(run)
    flight(run)
    tuning(run)
    training(run)
    evolved_schedules(run)
    dots(run, "capture_rate_pct", "Flights captured (%)", "Capture rate in each test condition", "07_capture_rate")
    dots(run, "worst5_delta_v", "Worst-5% delta-v (m/s)", "Worst-case fuel cost, with 95% confidence intervals",
         "08_worst_case_delta_v", "worst5_low", "worst5_high", True)
    advantage(run)
    tails(run)
    density_effect(run)
    maps(run)
    map_area(run)
    computing(run)
    heat_and_load(run)
    repeat_runs(run)
    success(run)
    rolling(run)
    gain_plot(run)
    strategy(run)
