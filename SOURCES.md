# Where the numbers come from

All values are in `aerocapture/settings.py`.

| Setting | Value | Source |
|---|---|---|
| `MU`, `R_EQ`, `R_POLE` | 4.2828e13 m^3/s^2, 3396.2 km, 3376.2 km | NASA Mars Fact Sheet |
| `entry_fit` atmosphere | 0.0158 kg/m^3, 9354.5 m | Mars entry studies, e.g. arXiv:2201.09455 |
| `fact_sheet` atmosphere | 0.016 kg/m^3, 11.0 km | NASA Mars Fact Sheet |
| `BRAKING_LATITUDE_DEG` | 72 | Assumption: latitude where most braking happens |
| `MASS`, `AREA`, `CL`, `CD`, `NOSE_RADIUS` | 60 t, 65 m^2, 1.36, 2.51, 1 m | Matz et al., NTRS 20160014583 |
| `R_ENTRY`, `V_ENTRY` | 3522 km, 6200 m/s | Matz et al. |
| Target orbit | 250 km by 33,793 km altitude | Matz et al. |
| `GAMMA_ENTRY_DEG` | -11.7 deg | Shallowest angle with every flight captured in a 1,000-flight scan (`choose_entry_angle`) |
| `K_SUTTON_GRAVES` | 1.9027e-4 | Sutton-Graves constant for Mars |
| `BANK_RATE_LIMIT_DEG` | 15 deg/s | Matz et al. |
| `BANK_ACCEL_LIMIT_DEG` | 5 deg/s^2 | Matz et al., p. 3 |
| `ENTRY_ANGLE_RANGE_DEG`, `AERO_RANGE` | 0.2 deg, 10% | Matz et al., Table 1 |
| `DENSITY_3SIGMA` | 50% | Girija, arXiv:2310.10067 (50 to 80 km) |
| `WAVE_AMPLITUDE` | up to 10% | Chadalavada et al., NTRS 20240014415, p. 10 (they used 5 to 20%) |
| `WAVE_LENGTH_KM` | 5 to 30 km | Assumption |
| `DUST_FACTOR` | 2 to 3 times | Model result quoted in Farahat et al. 2021, doi:10.1029/2021JE006868 (above 30 km) |
| `DUST_REFERENCE_ALT` | 40 km | Assumption: altitude where the dust factor applies |
| `AERO_UNSEEN` | 10 to 20% | Approved project plan |
| `JUMP_SIZE`, `JUMP_TIME` | 20 to 50%, 120 to 240 s after entry | Assumptions: a sudden density change that lasts for the rest of the flight |
| Altitude, speed and drag sensor errors | 2 km, 1.2 m/s, 0.3 m/s^2 (3 sigma) | Gelly 2026, Table 1, medium regime |
| `NAV_ANGLE_3SIGMA_DEG`, `NAV_JITTER_3SIGMA` | 0.02 deg, 0.1 m/s^2 | Assumptions |
| `FAILURE_DELTA_V` | about 1507 m/s | Calculated: cost of entering the same orbit with rockets alone |
| `MAP_TOLERANCE_KM` | 1000 km | Choice, not final |
| `ROLL_PENALTY` | 0.01 m/s per degree | Choice: discourages needless rolling |
| `SUCCESS_CAPTURE_PCT` | 99.7% | 3-sigma success, as in Matz et al., p. 4 |
| `SUCCESS_DELTA_V_P99` | 40 m/s | Correction budget in Matz et al., p. 5 |
| Corridor to match | -12.9 to -11.0 deg | Matz et al., p. 4 |
