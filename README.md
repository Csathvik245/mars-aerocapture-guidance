# Mars Aerocapture Guidance

A science fair project by Sathvik Chokkaraju.

Aerocapture slows a spacecraft into orbit with one pass through a planet's atmosphere. This project compares three ways to steer that pass at Mars: a predictor-corrector, a fixed bank-angle schedule evolved by a genetic algorithm, and a feedback law evolved by a genetic algorithm.

**Status:** in progress. No final results yet.

## Folders
| Folder | Contents |
|---|---|
| `aerocapture/` | Settings, simulator, guidance methods, genetic algorithm |
| `experiments/` | Scripts that run each part |
| `results/` | Data from the experiments |
| `figures/` | Graphs |
| `tests/` | Automatic tests |

## Run it
```
python -m pip install -r requirements.txt
python -m pytest
python -m experiments.validate
python -m experiments.choose_entry_angle
python run_experiment.py --quick
```
`--quick` is a small practice run. It saves to `practice/`, which is not uploaded.

The full experiment has six steps, run in this order:
```
python run_experiment.py tune
python run_experiment.py train
python run_experiment.py test
python run_experiment.py maps
python run_experiment.py timing
python run_experiment.py figures
```

| Step | What it does | Saved in |
|---|---|---|
| `tune` | 60 random settings for the predictor-corrector | `results/tuning/` |
| `train` | Genetic algorithm, 3 runs each for the closed-loop and open-loop laws | `results/training/` |
| `test` | 10,000 new flights per method in each of 6 conditions | `results/tests/` |
| `maps` | 50 by 50 capture maps | `results/maps/` |
| `timing` | Time per guidance step over 100,000 steps | `results/timing/` |
| `figures` | 20 graphs | `figures/` |

Status codes in the test files: 1 captured, 2 crashed, 3 escaped.

## Closed-loop law
```
bank = schedule(speed) + KP(speed) * error + KD(speed) * rate of change of error
```
The error comes from the predicted apoapsis. The law has 12 numbers: 8 bank angles, and KP and KD at the fastest and slowest speeds.

Training and tuning minimize the average of the worst 5% of delta-v plus a small charge for rolling. The final tests report delta-v without that charge.

## Goals set before the full experiment
- At least 99.7% of flights captured.
- 99th percentile delta-v of 40 m/s or less.

## Simplifications
- Mars does not rotate, and there is no wind.
- Motion is in one plane, so bank reversals have no effect and are not included.
- Lift and drag coefficients are constant during a flight.
- Heating is convective only.

Sources for every number are in [SOURCES.md](SOURCES.md).
