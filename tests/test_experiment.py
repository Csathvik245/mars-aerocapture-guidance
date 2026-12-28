import numpy as np
import pytest
from aerocapture import settings as S
from aerocapture.scenarios import (CONDITIONS, PICK_SEED, TEST_SEEDS, TRAIN_SEEDS, TUNE_SEED,
                                   make_scenarios, nominal_scenario, with_failures)
from aerocapture.predictor_corrector import DEFAULT_PARAMS, fly_pc_many
from aerocapture.simulator import NOMINAL_ATM, roll
from experiments import common
from experiments.capture_maps import grid
from experiments.common import FULL, Run
from experiments.final_tests import bootstrap


def test_test_seeds_are_never_used_in_training():
    training = {TRAIN_SEEDS + 10_000 * run + g for run in range(1, FULL["runs"] + 1) for g in range(FULL["gens"])}
    testing = {TEST_SEEDS + i for i in range(len(CONDITIONS))}
    assert not testing & (training | {PICK_SEED, TUNE_SEED})


def test_failures_are_charged():
    flights = np.array([[1, 20.0, 0, 0, 0, 0, 0, 0], [2, np.nan, 0, 0, 0, 0, 0, 0]])
    assert with_failures(flights).tolist() == [20.0, S.FAILURE_DELTA_V]


def test_same_flight_gives_same_answer_with_sensor_noise():
    s = make_scenarios(4, 5, "sensor errors")
    a, b = (fly_pc_many(DEFAULT_PARAMS, s, NOMINAL_ATM) for _ in range(2))
    assert np.array_equal(a, b, equal_nan=True)


def test_bootstrap_interval_contains_the_mean():
    low, high = bootstrap([np.arange(100.0)], 200, np.mean)
    assert low < 49.5 < high


def test_map_grid_covers_every_combination():
    s, angles, densities = grid(5)
    assert len({(a, d) for a, d in zip(angles, densities)}) == 25
    assert s.shape == (25, len(nominal_scenario()))


def test_changed_settings_stop_the_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    run = Run(quick=True)
    run.freeze_settings()
    run.freeze_settings()
    monkeypatch.setattr(S, "GAMMA_ENTRY_DEG", -99.0)
    with pytest.raises(SystemExit):
        run.freeze_settings()


def test_density_jump_changes_the_flight():
    s = np.array([nominal_scenario()] * 2)
    s[1, 14:16] = 150.0, 1.4
    flights = fly_pc_many(DEFAULT_PARAMS, s, NOMINAL_ATM)
    assert flights[0, 4] != flights[1, 4]


def test_roll_respects_limits_and_arrives():
    bank = rate = 0.0
    for _ in range(200):
        old = rate
        bank, rate = roll(bank, rate, 90.0, S.BANK_RATE_LIMIT_DEG, S.BANK_ACCEL_LIMIT_DEG, S.DT)
        assert abs(rate) <= S.BANK_RATE_LIMIT_DEG + 1e-9
        assert abs(rate - old) <= S.BANK_ACCEL_LIMIT_DEG * S.DT + 1e-9
        assert bank < 91
    assert abs(bank - 90) < 0.1
