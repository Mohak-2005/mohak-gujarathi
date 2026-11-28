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
5. **Network weather events and peer test (`check_anomalies_with_peer_test`)**: Masks all intervals already flagged `exclude` or `correct`, removes each station's time-of-day median daily cycle, and detects anomaly events (`|z| >= 4`) across `temp_c`, `rh_pct`, `pressure_hpa`, and `wind_kmh`. Candidates pass the peer test (`keep`) only if unmasked peer median change is >= 50% of station change in the same sign AND the station-minus-peer difference stays within `z <= 3`; corroborated events are clustered across stations and channels (±12 h) with at least half of unmasked stations involved, ranked by `n_stations * median(|z|)`, and budgeted to top `ceil(n_days / 7)` rows (one `keep` row per network event).
6. **Single-station deviation detector (`check_single_station_deviations`)**: Scans unflagged `station - peer_median` anomaly differences for sustained excursions (`|z| >= 6` lasting ≥ 1 h) or large 24 h mean shifts (`|z| >= 6`) where peers did not move -> `exclude`.
7. **Step / scale changes (`check_step_scale_changes`)**: Evaluates persistent baseline changes in station-minus-peer series and wind log-ratio series, refining the changepoint on a 30-minute rolling median within ±12 h of a 12 h coarse split and verifying 3 hours prior reflect the old baseline (`action=correct`).
8. **GPS & Solar noon clock / metadata validation (`check_gps`, `check_solar_noon`)**: Parses NMEA `$GPRMC`/`$GPGGA` sentences for > 1 km position mismatches (`channel=metadata`, `action=correct`) and stable clock shifts (`action=correct`), with longitude solar-noon backup if GPS is absent.
9. **Maintenance log correlation (`check_maintenance_log`)**: Attaches channel-relevant non-routine volunteer maintenance notes within ±1 day of non-whole-period flags; never creates flags from notes alone.

## What I did not get to

1. Elevation-dependent multiplicative wind scaling across stations in the anomaly peer difference test (high ridge winds exceed valley amplitude in raw km/h).
2. Circular 2D vector wind direction (`u`/`v`) anomaly decomposition.
3. Dual-frequency GPS satellite SNR multipath analysis.
