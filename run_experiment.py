import argparse, time
from aerocapture import settings as S
from experiments import capture_maps, figures, final_tests, timing, train, tune
from experiments.common import Run

STEPS = dict(tune=tune, train=train, test=final_tests, maps=capture_maps, timing=timing, figures=figures)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="*", help="any of: " + ", ".join(STEPS) + " (default: all)")
    p.add_argument("--quick", action="store_true", help="small practice run, saved in the practice folder")
    a = p.parse_args()
    unknown = [s for s in a.steps if s not in STEPS]
    if unknown:
        raise SystemExit(f"Unknown step: {', '.join(unknown)}. Choose from {', '.join(STEPS)}.")
    if not a.quick and not S.CHOICES_CONFIRMED:
        raise SystemExit("Stopped: make your choices in aerocapture/settings.py, write down why,\n"
                         "then set CHOICES_CONFIRMED = True. To practice first, add --quick.")
    run = Run(a.quick)
    run.freeze_settings()
    for step in a.steps or STEPS:
        print(f"\n=== {step} ===", flush=True)
        start = time.perf_counter()
        STEPS[step].main(run)
        print(f"{step} took {(time.perf_counter() - start) / 60:.1f} minutes")
