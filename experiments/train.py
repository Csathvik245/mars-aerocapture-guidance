from aerocapture.scenarios import make_scenarios, unsavable, PICK_SEED
from aerocapture.train_ga import train_and_save


def main(run):
    share = unsavable(make_scenarios(2000, PICK_SEED)).mean()
    print(f"scenarios no guidance could save: {100 * share:.1f} %")
    if share >= 0.05:
        raise SystemExit("Stopped: 5% or more cannot be saved, so every worst-5% score would be the failure value.\n"
                         "Choose a steeper GAMMA_ENTRY_DEG.")
    size, folder = run.size, run.results / "training"
    for law in ("closed", "open"):
        for number in range(1, size["runs"] + 1):
            name = f"{law}_run{number}"
            if (folder / f"law_{name}.json").exists():
                print(f"{name} already done, skipping")
                continue
            print(f"\ntraining {name}")
            train_and_save(name, law, number, size["pop"], size["gens"], size["train_flights"], folder)
