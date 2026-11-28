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
4. **Peer comparison and real weather (`check_peer_comparison`)**: Aligns stations against their most correlated peers. Detects rain gauge funnel clog dumps and scans backwards to exclude preceding undercount periods where peers recorded rain but the station recorded zero. Evaluates rapid changes and 24h rolling shifts across all channels; when a change is confirmed by most peers in the same direction within ±6 h, flags as `keep` with peer names and quantitative evidence.
5. **Step / scale changes (`check_step_scale_changes`)**: Evaluates persistent baseline changes (>= 24 h) in station-minus-peer series (for additive channels like pressure) and log-ratio series (for wind speed). Pinpoints the exact change point at 10-minute resolution using median split optimization, deriving exact additive offsets or multiplicative scale factors for `action=correct`.
6. **GPS validation (`check_gps`)**: Parses NMEA `$GPRMC` and `$GPGGA` sentences (ignoring invalid fix `V` rows). Compares median GPS position against `stations.csv`; flags discrepancies > 1 km as `channel=metadata` with `action=correct` providing the true coordinates. Compares GPS satellite time against logger time to detect stable clock shifts (`action=correct`).
7. **Solar noon backup (`check_solar_noon`)**: Computes theoretical solar noon from longitude (`12 - lon/15`) and compares against daily peak solar irradiance (`ghi_wm2`) as a clock verification backup when GPS is missing.
8. **Maintenance log correlation (`check_maintenance_log`)**: Correlates volunteer maintenance notes with flags on the same station within a ±1 day window matching relevant channel keywords. Never creates a flag from a note alone, excludes routine notes with nothing to report, and never attaches notes to metadata or whole-period flags.

## What I did not get to

1. Automated elevation-dependent atmospheric lapse rate modeling for mountain ridge stations beyond correlation-based peer ranking.
2. 2D vector wind decomposition (u and v components) to model localized terrain-induced steering and valley channeling effects.
3. Dual-frequency GPS satellite SNR multipath analysis.
