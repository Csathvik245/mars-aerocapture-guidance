import json
from pathlib import Path
import numpy as np
import pandas as pd
from aerocapture import settings as S
from aerocapture.evolved_guidance import OPEN, CLOSED, fly_evolved, fly_evolved_many
from aerocapture.predictor_corrector import fly_pc, fly_pc_many
from aerocapture.simulator import NOMINAL_ATM

ROOT = Path(__file__).resolve().parent.parent
PC, OPEN_GA, CLOSED_GA = "Predictor-corrector", "Open-loop GA", "Closed-loop GA"
METHODS = [PC, OPEN_GA, CLOSED_GA]
SHORT = {PC: "predictor_corrector", OPEN_GA: "open_loop", CLOSED_GA: "closed_loop"}

FULL = dict(tune_trials=60, tune_flights=200, tune_finalists=5, tune_final_flights=1000,
            pop=100, gens=200, train_flights=200, runs=3,
            test_flights=10_000, bootstrap=1000, grid=50, timing_steps=100_000)
QUICK = dict(tune_trials=4, tune_flights=40, tune_finalists=2, tune_final_flights=60,
             pop=24, gens=10, train_flights=60, runs=2,
             test_flights=200, bootstrap=200, grid=12, timing_steps=2_000)


class Run:
    def __init__(self, quick):
        self.quick = quick
        self.size = QUICK if quick else FULL
        self.results = ROOT / ("practice/results" if quick else "results")
        self.figures = ROOT / ("practice/figures" if quick else "figures")
        for name in ("tuning", "training", "tests", "maps", "timing"):
            (self.results / name).mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)

    def freeze_settings(self):
        now = {k: v for k, v in vars(S).items() if k.isupper() and k != "CHOICES_CONFIRMED"}
        now = json.loads(json.dumps(now))
        path = self.results / "settings_used.json"
        if path.exists():
            before = json.loads(path.read_text())
            changed = [k for k in now if now[k] != before.get(k)]
            if changed:
                raise SystemExit(f"Stopped: {', '.join(changed)} changed since this experiment started.\n"
                                 f"Mixing settings would make the comparison unfair. Undo the change, or delete\n"
                                 f"everything in {self.results} and start again.")
        path.write_text(json.dumps(now, indent=1))

    def need(self, path, step):
        if not path.exists():
            raise SystemExit(f"Run the '{step}' step first.")
        return path

    def pc_params(self):
        path = self.need(self.results / "tuning/best_settings.json", "tune")
        return np.array(json.loads(path.read_text())["params"])

    def laws(self, name):
        files = sorted((self.results / "training").glob(f"law_{name}_run*.json"))
        if not files:
            raise SystemExit("Run the 'train' step first.")
        return [json.loads(f.read_text()) for f in files]

    def best_law(self, name):
        return min(self.laws(name), key=lambda law: law["pick_score"])

    def fly_many(self, method, scenarios, genes=None):
        if method == PC:
            return fly_pc_many(self.pc_params(), scenarios, NOMINAL_ATM)
        name, law = ("open", OPEN) if method == OPEN_GA else ("closed", CLOSED)
        if genes is None:
            genes = self.best_law(name)["genes"]
        return fly_evolved_many(law, np.array(genes), scenarios)

    def fly_trace(self, method, scenario):
        trace = np.full((int(S.T_MAX / S.DT), 6), np.nan)
        if method == PC:
            fly_pc(scenario, self.pc_params(), NOMINAL_ATM, trace)
        else:
            name, law = ("open", OPEN) if method == OPEN_GA else ("closed", CLOSED)
            fly_evolved(law, np.array(self.best_law(name)["genes"]), scenario, trace)
        return trace[~np.isnan(trace[:, 0])]

    def read(self, path, step):
        return pd.read_csv(self.need(self.results / path, step))
