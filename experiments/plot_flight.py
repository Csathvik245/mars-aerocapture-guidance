import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aerocapture import settings as S
from aerocapture.simulator import NOMINAL_ATM
from aerocapture.predictor_corrector import fly_pc, DEFAULT_PARAMS
from aerocapture.scenarios import nominal_scenario

trace = np.full((int(S.T_MAX / S.DT), 6), np.nan)
fly_pc(nominal_scenario(), DEFAULT_PARAMS, NOMINAL_ATM, trace)
t = trace[:, 0]
fig, axes = plt.subplots(4, 1, figsize=(7, 8), sharex=True, constrained_layout=True)
for ax, y, label in zip(axes, (trace[:, 1]/1e3, trace[:, 2]/1e3, np.degrees(trace[:, 4]), trace[:, 5]),
                        ("Altitude (km)", "Speed (km/s)", "Bank angle (deg)", "Load (Earth g)")):
    ax.plot(t, y, color="#b5451b"); ax.set_ylabel(label); ax.grid(alpha=.3)
axes[-1].set_xlabel("Time since entry (s)")
axes[0].set_title("Predictor-corrector flight, nominal Mars atmosphere")
fig.savefig("figures/flight.png", dpi=150)
