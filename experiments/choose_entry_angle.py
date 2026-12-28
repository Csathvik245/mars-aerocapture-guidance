import numpy as np
from aerocapture import settings as S
from aerocapture.simulator import NOMINAL_ATM, CAPTURED
from aerocapture.scenarios import make_scenarios, unsavable, with_failures, worst_5_percent, ANGLE_SEED
from aerocapture.predictor_corrector import fly_pc_many, DEFAULT_PARAMS

if __name__ == "__main__":
    print("entry angle   unsavable   baseline captured   worst-5% delta-v   highest g   highest heat")
    for angle in np.arange(-11.3, -12.45, -0.1):
        S.GAMMA_ENTRY_DEG = angle
        s = make_scenarios(1000, ANGLE_SEED)
        f = fly_pc_many(DEFAULT_PARAMS, s, NOMINAL_ATM)
        print(f"{angle:8.1f} deg {100*unsavable(s).mean():9.1f} % {100*(f[:,0]==CAPTURED).mean():15.1f} % "
              f"{worst_5_percent(with_failures(f)):15.1f} m/s {f[:,5].max():10.2f} {f[:,4].max():11.0f} W/cm2", flush=True)
