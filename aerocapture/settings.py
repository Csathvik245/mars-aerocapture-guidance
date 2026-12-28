import hashlib, math, tempfile
from pathlib import Path
import numba

_text = b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
numba.config.CACHE_DIR = str(Path(tempfile.gettempdir()) / "aerocapture_cache" / hashlib.sha256(_text).hexdigest()[:16])

MU = 4.2828e13
R_EQ = 3396.2e3
R_POLE = 3376.2e3

ATMOSPHERES = {
    "entry_fit": (0.0158, 9354.5),
    "fact_sheet": (0.016, 11.0e3),
}
RHO0, H_SCALE = ATMOSPHERES["entry_fit"]

BRAKING_LATITUDE_DEG = 72.0
R_MARS = R_EQ - (R_EQ - R_POLE) * math.sin(math.radians(BRAKING_LATITUDE_DEG)) ** 2

MASS = 60000.0
AREA = 65.0
CL = 1.36
CD = 2.51
NOSE_RADIUS = 1.0

R_ENTRY = 3522e3
V_ENTRY = 6200.0
GAMMA_ENTRY_DEG = -11.7
TARGET_APOAPSIS_ALT = 33793e3
TARGET_PERIAPSIS_ALT = 250e3
R_APO_TARGET = R_EQ + TARGET_APOAPSIS_ALT
R_PERI_TARGET = R_EQ + TARGET_PERIAPSIS_ALT

K_SUTTON_GRAVES = 1.9027e-4

BANK_RATE_LIMIT_DEG = 15.0
BANK_ACCEL_LIMIT_DEG = 5.0
G_EARTH = 9.80665

DT = 0.25
DT_PREDICT = 2.0
T_MAX = 3000.0

CHOICES_CONFIRMED = True
def _rocket_only_delta_v():
    speed = lambda energy: math.sqrt(2 * (energy + MU / R_PERI_TARGET))
    return speed(V_ENTRY**2 / 2 - MU / R_ENTRY) - speed(-MU / (R_PERI_TARGET + R_APO_TARGET))
FAILURE_DELTA_V = round(_rocket_only_delta_v())
MAP_TOLERANCE_KM = 1000.0
ROLL_PENALTY = 0.01
SUCCESS_CAPTURE_PCT = 99.7
SUCCESS_DELTA_V_P99 = 40.0

ENTRY_ANGLE_RANGE_DEG = 0.2
AERO_RANGE = 0.10
DENSITY_3SIGMA = 0.50
WAVE_AMPLITUDE = 0.10
WAVE_LENGTH_KM = (5.0, 30.0)

DUST_FACTOR = (2.0, 3.0)
DUST_REFERENCE_ALT = 40e3
AERO_UNSEEN = (0.10, 0.20)
JUMP_SIZE = (0.20, 0.50)
JUMP_TIME = (120.0, 240.0)
NAV_ALTITUDE_3SIGMA = 2000.0
NAV_SPEED_3SIGMA = 1.2
NAV_DRAG_3SIGMA = 0.3
NAV_ANGLE_3SIGMA_DEG = 0.02
NAV_JITTER_3SIGMA = 0.1

PUB_STEEP_DEG = -12.9
PUB_SHALLOW_DEG = -11.0
