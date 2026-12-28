import argparse, json, time
import numpy as np
import pandas as pd
from aerocapture import settings as S
from aerocapture.scenarios import make_scenarios, unsavable, score, TRAIN_SEEDS, PICK_SEED
from aerocapture.evolved_guidance import OPEN, CLOSED, LOWER, UPPER, N_KNOTS, fly_population

TOURNAMENT = 3
ELITES = 2
CROSSOVER_CHANCE = 0.8
MUTATION_CHANCE = 0.2
MUTATION_SIZE = 0.10


def next_generation(pop, scores, lower, upper, rng):
    pick = lambda: pop[min(rng.integers(len(pop), size=TOURNAMENT), key=lambda i: scores[i])]
    children = [pop[i].copy() for i in np.argsort(scores)[:ELITES]]
    while len(children) < len(pop):
        a, b = pick(), pick()
        if rng.random() < CROSSOVER_CHANCE:
            w = rng.uniform(-0.25, 1.25, len(a))
            child = w * a + (1 - w) * b
        else:
            child = a.copy()
        hit = rng.random(len(child)) < MUTATION_CHANCE
        child += hit * rng.normal(0, MUTATION_SIZE, len(child)) * (upper - lower)
        children.append(np.clip(child, lower, upper))
    return np.array(children)


def train(law, pop_size, gens, n_scen, run, verbose=True):
    lower, upper = LOWER[law], UPPER[law]
    rng = np.random.default_rng(run)
    pop = rng.uniform(lower, upper, (pop_size, len(lower)))
    history, champions = [], []
    for g in range(gens):
        scen = make_scenarios(n_scen, TRAIN_SEEDS + 10_000 * run + g)
        s = score(fly_population(law, pop, scen, S.FAILURE_DELTA_V, S.ROLL_PENALTY))
        champions.append(pop[np.argmin(s)].copy())
        history.append((g, s.min(), np.median(s)))
        if verbose and (g % 10 == 0 or g == gens - 1):
            print(f"generation {g:3d}   best {s.min():8.1f}   middle {np.median(s):8.1f}")
        pop = next_generation(pop, s, lower, upper, rng)
    champions = np.array(champions)
    s = score(fly_population(law, champions, make_scenarios(2000, PICK_SEED), S.FAILURE_DELTA_V, S.ROLL_PENALTY))
    return champions[np.argmin(s)], s.min(), pd.DataFrame(history, columns=["generation", "best", "median"])


def train_and_save(name, law_name, run, pop, gens, n_scen, folder):
    law = CLOSED if law_name == "closed" else OPEN
    fly_population(law, LOWER[law][None, :].copy(), make_scenarios(1, 0), S.FAILURE_DELTA_V, S.ROLL_PENALTY)
    t = time.perf_counter()
    genes, picked, history = train(law, pop, gens, n_scen, run)
    t = time.perf_counter() - t
    history.to_csv(folder / f"history_{name}.csv", index=False)
    info = dict(law=law_name, run=run, genes=genes.tolist(), pick_score=float(picked), train_seconds=t,
                flights=pop * gens * n_scen + gens * 2000)
    (folder / f"law_{name}.json").write_text(json.dumps(info, indent=1))
    print(f"{name}: {info['flights']:,} flights in {t:.0f} s, score on the picking set {picked:.1f} m/s")
    return info


if __name__ == "__main__":
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--law", choices=["open", "closed"], required=True)
    p.add_argument("--pop", type=int, default=100)
    p.add_argument("--gens", type=int, default=200)
    p.add_argument("--scenarios", type=int, default=200)
    p.add_argument("--run", type=int, default=1, help="different number = fresh random start")
    a = p.parse_args()
    print(f"scenarios no guidance could save: {100 * unsavable(make_scenarios(2000, PICK_SEED)).mean():.1f} %")
    folder = Path("practice"); folder.mkdir(exist_ok=True)
    print(train_and_save(f"{a.law}_run{a.run}", a.law, a.run, a.pop, a.gens, a.scenarios, folder)["genes"])
