Mohak Gujarathi
mohak.gujarathi@mitwpu.edu.in
VIDEO-LINK-HERE
Run: python check.py <pack_folder>

## Assumptions

1. All times are UTC. `end_utc` is the last bad reading, inclusive.
2. `keep` rows are written per station, never for "all stations".
3. `correct` is used only when the fix can be worked out from the data itself; otherwise `exclude`.
4. Every threshold is either derived from the data (robust statistics against the station's own history or its peers) or a physical limit with a one-line reason.
5. Maintenance notes add context to a flag but never create one without support from the data.

## What each check does

1. **Timestamps (`check_timestamps`)**: Detects backwards time jumps, missing reading gaps exceeding `logger_interval_min`, and duplicate timestamps. Compares data across duplicates to `correct` identical records by dropping redundant copies, or `exclude` conflicting records.
2. **Physical limits and isolated spikes (`check_impossible_and_spikes`)**: Enforces meteorologically plausible physical bounds (e.g. relative humidity [0, 100] %, temperature [-60, 60] °C, pressure [500, 1100] hPa, wind [0, 300] km/h, solar irradiance [0, 1500] W/m²). Identifies isolated single-sample spikes deviating by > 10× MAD from local median with immediate baseline recovery.
3. **Stuck sensor (`check_stuck_sensors`)**: Detects consecutive identical non-zero readings persisting for >= 3 hours with zero variance. Ignores zero runs for channels where zero is physically valid (calm wind, nighttime sunlight, rain).
4. **Rain peer comparison (`check_peer_comparison`)**: Compares daily rainfall totals against peers to detect rain gauge funnel clog dumps and scans backwards to exclude preceding undercount periods where peers recorded rain while the station recorded zero.
5. **Anomaly detection and unified peer test (`check_anomalies_with_peer_test`)**: Masks intervals already flagged `exclude` or `correct` so faulty stations never bias peer baselines, removes each station's time-of-day median daily cycle, ranks peers by correlation of the anomaly series, and runs three detectors across all non-rain channels (`fast_3h`, `shift_24h`, `excursion_24h`) at MAD robust |z| >= 4. Every candidate undergoes the unified ±6 h peer test: corroborated by at least half of available unmasked peers above their own noise level -> `keep` (merging events within 12 h and listing peers with numbers); uncorroborated -> `exclude`.
6. **Step / scale changes (`check_step_scale_changes`)**: Evaluates persistent baseline changes in station-minus-peer series (additive channels) and log-ratio series (wind speed). Finds a coarse 12 h split and pinpoints the exact changepoint at 10-minute resolution within ±12 h (setting `start_utc` to the first reading after the split), deriving exact additive offsets or multiplicative scale factors (`action=correct`).
7. **GPS validation (`check_gps`)**: Parses NMEA `$GPRMC` and `$GPGGA` sentences (ignoring invalid fix `V` rows). Compares median GPS position against `stations.csv`; flags discrepancies > 1 km as `channel=metadata` with `action=correct`. Compares GPS satellite time against logger time to detect stable clock shifts (`action=correct`).
8. **Solar noon backup (`check_solar_noon`)**: Computes theoretical solar noon from longitude (`12 - lon/15`) and compares against daily peak solar irradiance (`ghi_wm2`) as a clock verification backup when GPS is missing.
9. **Maintenance log correlation (`check_maintenance_log`)**: Correlates volunteer maintenance notes with flags on the same station within a ±1 day window matching relevant channel keywords. Never creates a flag from a note alone, excludes routine notes, and never attaches notes to metadata or whole-period flags.

## What I did not get to

1. Automated elevation-dependent atmospheric lapse rate modeling for mountain ridge stations beyond correlation-based anomaly peer ranking.
2. Circular 2D vector wind direction (`u`/`v`) anomaly decomposition.
3. Dual-frequency GPS satellite SNR multipath analysis.
