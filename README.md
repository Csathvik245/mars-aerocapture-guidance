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
python -m experiments.plot_flight
python -m aerocapture.train_ga --law closed --pop 30 --gens 15 --scenarios 100
```

## Simplifications
- Mars does not rotate, and there is no wind.
- Motion is in one plane, so bank reversals have no effect and are not included.
- Lift and drag coefficients are constant during a flight.
- The bank angle has a rate limit but no acceleration limit.
- Heating is convective only.

Sources for every number are in [SOURCES.md](SOURCES.md).

## AI use
Claude (Anthropic) wrote the initial version of this code. The feedback inputs (predicted apoapsis error and its rate of change) were chosen by Sathvik Chokkaraju.
