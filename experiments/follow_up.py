import argparse, math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit, prange
from aerocapture import settings as S
from aerocapture.evolved_guidance import CLOSED, N_KNOTS, fly_evolved, fly_evolved_many, remaining_drag_loss
from aerocapture.predictor_corrector import fly_pc_many
from aerocapture.scenarios import make_scenarios, with_failures, worst_5_percent
from aerocapture.simulator import CAPTURED, NOMINAL_ATM, density, rk4
from experiments.common import CLOSED_GA, PC, Run
from experiments.figures import COLOR, INK, LINE, save

FOLLOW_UP_SEEDS = 4_000_000
CONDITIONS = ["training-like", "dust storm", "density jumps", "all combined"]
TIMES = np.arange(100, 301, 10)
LAW, STRONG, NO_FEEDBACK, WIDE = "Evolved law", "Law, strong feedback early", "Law, no feedback", "Predictor-corrector, wide limits"


@njit
def exit_speed(r, v, gam, atm, cl, cd, dt, jump_time, jump):
    t = 0.0
    jumped = False
    while t < S.T_MAX:
        if not jumped and t >= jump_time:
            atm = atm.copy()
            atm[0] *= jump
            jumped = True
        r, v, gam = rk4(r, v, gam, math.pi / 2, atm, cl, cd, dt)
        t += dt
        if r <= S.R_MARS:
            return np.nan
        if r >= S.R_ENTRY and gam > 0:
            return math.sqrt(max(0.0, v * v + 2 * S.MU * (1 / S.R_ENTRY - 1 / r)))
    return np.nan


@njit(parallel=True)
def prediction_errors(genes, scenarios, times, nominal):
    out = np.full((len(scenarios), len(times), 2), np.nan)
    for k in prange(len(scenarios)):
        s = scenarios[k]
        trace = np.full((int(S.T_MAX / S.DT), 6), np.nan)
        fly_evolved(CLOSED, genes, s, trace)
        cl, cd = S.CL * s[6], S.CD * s[7]
        for j in range(len(times)):
            row = trace[int(times[j] / S.DT)]
            if np.isnan(row[0]):
                continue
            alt, v, gam = row[1], row[2], row[3]
            r = alt + S.R_MARS
            atm = s[1:6].copy()
            wait, jump = s[14] - times[j], s[15]
            if wait <= 0:
                atm[0] *= jump
                wait, jump = 1e9, 1.0
            truth = exit_speed(r, v, gam, atm, cl, cd, S.DT, wait, jump)
            qs_m = 0.5 * density(alt, atm) * v * v * S.AREA / S.MASS
            left = v * remaining_drag_loss(r, v, gam, qs_m * cd)
            energy = left * left / 2 - S.MU / r
            formula = math.sqrt(max(0.0, 2 * (energy + S.MU / S.R_ENTRY)))
            scale = density(alt, atm) / density(alt, nominal)
            simulated = exit_speed(r, v, gam, nominal, cl * scale, cd * scale, S.DT_PREDICT, 1e9, 1.0)
            out[k, j, 0] = formula - truth
            out[k, j, 1] = simulated - truth
    return out


def versions(run):
    genes = np.array(run.best_law("closed")["genes"])
    strong, none = genes.copy(), genes.copy()
    strong[N_KNOTS], strong[N_KNOTS + 2] = genes[N_KNOTS + 1], genes[N_KNOTS + 3]
    none[N_KNOTS:] = 0
    params = run.pc_params()
    wide = params.copy()
    wide[1], wide[2] = 15.0, 165.0
    return {LAW: ("law", genes), STRONG: ("law", strong), NO_FEEDBACK: ("law", none), PC: ("pc", params), WIDE: ("pc", wide)}


def main(run, flights):
    folder = run.results / "follow_up"
    folder.mkdir(exist_ok=True)
    genes = np.array(run.best_law("closed")["genes"])
    errors, rows = [], []
    for number, condition in enumerate(CONDITIONS):
        s = make_scenarios(flights, FOLLOW_UP_SEEDS + number, condition)
        e = np.abs(prediction_errors(genes, s[:max(50, flights // 5)], TIMES.astype(float), NOMINAL_ATM))
        for j, t in enumerate(TIMES):
            for i, method in enumerate((CLOSED_GA, PC)):
                values = e[:, j, i][~np.isnan(e[:, j, i])]
                if len(values):
                    errors.append(dict(condition=condition, time_s=t, method=method, median_error=np.median(values),
                                       error_90th=np.percentile(values, 90), flights=len(values)))
        for name, (kind, numbers) in versions(run).items():
            f = fly_evolved_many(CLOSED, numbers, s) if kind == "law" else fly_pc_many(numbers, s, NOMINAL_ATM)
            rows.append(dict(condition=condition, version=name, failures=int((f[:, 0] != CAPTURED).sum()), flights=flights,
                             worst5_delta_v=worst_5_percent(with_failures(f)),
                             worst5_delta_v_captured=worst_5_percent(f[f[:, 0] == CAPTURED, 1]), mean_roll_deg=f[:, 7].mean()))
            print(f"{condition:15s} {name:34s} failed {rows[-1]['failures']:5d} of {flights}   worst-5% "
                  f"{rows[-1]['worst5_delta_v']:7.1f} m/s   rolling {rows[-1]['mean_roll_deg']:6.0f} deg", flush=True)
    errors, table = pd.DataFrame(errors), pd.DataFrame(rows)
    errors.to_csv(folder / "prediction_error.csv", index=False, float_format="%.5g")
    table.to_csv(folder / "versions.csv", index=False, float_format="%.5g")
    print("\nMedian prediction error (m/s of exit speed)")
    print(errors[errors.time_s.isin([100, 140, 180, 220, 260])].pivot_table(
        index=["condition", "method"], columns="time_s", values="median_error", sort=False).round(1).to_string())
    plots(run, errors, table)


def plots(run, errors, table):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        for m, label in ((CLOSED_GA, "Closed-loop GA's formula"), (PC, "Predictor-corrector's simulation")):
            d = errors[(errors.condition == condition) & (errors.method == m)]
            ax.plot(d.time_s, d.median_error, color=COLOR[m], ls=LINE[m], lw=2, label=label)
        ax.set(title=condition.capitalize(), xlabel="Time since entry (s)")
    axes[0].set_ylabel("Median prediction error\n(m/s of exit speed)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2)
    save(run, fig, "21_prediction_error")
    names = [LAW, STRONG, NO_FEEDBACK, PC, WIDE]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        d = table[table.condition == condition].set_index("version").loc[names]
        y = np.arange(len(names))[::-1]
        colors = [COLOR[CLOSED_GA]] * 3 + [COLOR[PC]] * 2
        ax.scatter(d.worst5_delta_v, y, s=70, color=colors)
        for yy, value in zip(y, d.worst5_delta_v):
            ax.annotate(f"{value:.0f}", (value, yy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set(title=condition.capitalize(), xscale="log", xlim=(10, 4000), ylim=(-0.5, 4.7), xlabel="Worst-5% delta-v (m/s)")
    axes[0].set_yticks(np.arange(len(names))[::-1], names)
    save(run, fig, "22_why_it_works")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--flights", type=int, default=5000)
    main(Run(False), p.parse_args().flights)
