import math
import numpy as np
from aerocapture import settings as S
from aerocapture.simulator import NOMINAL_ATM, density, fly_constant_bank
from aerocapture.evolved_guidance import *
from aerocapture.scenarios import make_scenarios, score
from aerocapture.train_ga import train


def test_schedule_hits_its_points():
    g = np.arange(8.0)
    assert schedule(g, 0.0) == 0 and schedule(g, 1.0) == 7 and abs(schedule(g, 0.5) - 3.5) < 1e-12

def test_prediction_formula_matches_simulator():
    r, v, gam = S.R_MARS + 45e3, 4900.0, math.radians(3.0)
    drag = 0.5 * density(45e3, NOMINAL_ATM) * v * v * S.AREA / S.MASS * S.CD
    ra = fly_constant_bank(r, v, gam, math.pi / 2, NOMINAL_ATM, S.CL, S.CD, S.DT)[1]
    assert abs(apoapsis_error(r, v, gam, drag) - (1 - S.R_APO_TARGET / ra)) < 0.05

def test_more_drag_means_lower_prediction():
    a = (S.R_MARS + 45e3, 5000.0, math.radians(2.0))
    assert apoapsis_error(*a, 5.0) < apoapsis_error(*a, 2.0)

def test_score():
    assert score(np.arange(1.0, 101.0)[None, :])[0] == 98
    few, many = np.full((1, 100), 10.0), np.full((1, 100), 10.0)
    few[0, :10] = many[0, :50] = S.FAILURE_DELTA_V
    assert score(few)[0] < score(many)[0]

def test_training_is_repeatable():
    a = train(CLOSED, 6, 2, 10, 1, False)[0]
    assert np.array_equal(a, train(CLOSED, 6, 2, 10, 1, False)[0])
