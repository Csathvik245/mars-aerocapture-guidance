import json, time
import numpy as np
import pandas as pd
from aerocapture.predictor_corrector import DEFAULT_PARAMS, fly_pc_many
from aerocapture.scenarios import make_scenarios, score, with_failures, PICK_SEED, TUNE_SEED
from aerocapture.simulator import NOMINAL_ATM

NAMES = ["update_period_s", "min_bank_deg", "max_bank_deg", "filter_gain", "start_g", "bank_rate_deg_s"]


def random_params(rng):
    return np.array([rng.choice([0.5, 1.0, 2.0]), rng.uniform(15, 60), rng.uniform(120, 165),
                     rng.uniform(0.05, 1.0), rng.uniform(0.02, 0.3), rng.uniform(5, 15)])


def evaluate(params, scenarios):
    return float(score(with_failures(fly_pc_many(params, scenarios, NOMINAL_ATM)))[0])


def main(run):
    out = run.results / "tuning/best_settings.json"
    if out.exists():
        print("tuning already done, skipping")
        return
    size = run.size
    fly_pc_many(DEFAULT_PARAMS, make_scenarios(1, 0), NOMINAL_ATM)
    start = time.perf_counter()
    rng = np.random.default_rng(0)
    trials = [DEFAULT_PARAMS] + [random_params(rng) for _ in range(size["tune_trials"] - 1)]
    scenarios = make_scenarios(size["tune_flights"], TUNE_SEED)
    rows = []
    for i, params in enumerate(trials):
        rows.append(dict(trial=i, **dict(zip(NAMES, params)), score=evaluate(params, scenarios)))
        if (i + 1) % 10 == 0:
            print(f"trial {i + 1} of {len(trials)}, best so far {min(r['score'] for r in rows):.1f} m/s")
    table = pd.DataFrame(rows)
    final = make_scenarios(size["tune_final_flights"], PICK_SEED)
    finalists = table.nsmallest(size["tune_finalists"], "score").trial
    table["final_score"] = np.nan
    for i in finalists:
        table.loc[i, "final_score"] = evaluate(trials[i], final)
    seconds = time.perf_counter() - start
    table.to_csv(run.results / "tuning/all_trials.csv", index=False)
    best = int(table.final_score.idxmin())
    flights = len(trials) * len(scenarios) + len(finalists) * len(final)
    out.write_text(json.dumps(dict(params=trials[best].tolist(), names=NAMES, trial=best,
                                   pick_score=float(table.final_score[best]),
                                   seconds=seconds, flights=flights), indent=1))
    print(f"best was trial {best}: {table.final_score[best]:.1f} m/s, {flights:,} flights in {seconds:.0f} s")
