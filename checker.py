"""Weather-station data pack quality-control checker.

Usage: python checker.py <pack_folder> [--diagnose]
Writes flags.csv in the current working directory.
"""
from dataclasses import dataclass
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


# ==============================================================================
# DATA STRUCTURES & THRESHOLD CONSTANTS
# ==============================================================================

@dataclass
class MaintenanceNote:
    """Single parsed volunteer maintenance log entry."""
    date: str  # YYYY-MM-DD
    station_id: str
    text: str


@dataclass
class DataPack:
    """In-memory container for all station metadata, time series, GPS, and notes."""
    pack_dir: str
    stations: pd.DataFrame
    data: Dict[str, pd.DataFrame]
    gps: Dict[str, pd.DataFrame]
    maintenance: List[MaintenanceNote]


@dataclass
class Event:
    """Single quality-control flag or candidate event."""
    station_id: str
    channel: str  # data column name, "all", or "metadata"
    start_utc: str  # YYYY-MM-DD HH:MM
    end_utc: str  # YYYY-MM-DD HH:MM
    issue: str  # a few words
    action: str  # exclude | correct | keep
    note: str  # ONE sentence of evidence with real numbers
    check_name: str = ""


DATA_COLUMNS = [
    "temp_c",
    "rh_pct",
    "pressure_hpa",
    "wind_kmh",
    "wind_dir_deg",
    "rain_mm",
    "ghi_wm2",
]

# Physical limits derived from surface meteorological constraints (all units match CSV)
PHYSICAL_LIMITS = {
    "rh_pct": (0.0, 100.0),        # Physical limit: relative humidity bounded by 0% and 100% saturation
    "temp_c": (-60.0, 60.0),       # Physical limit: terrestrial surface air temperature range in deg C
    "pressure_hpa": (500.0, 1100.0),  # Physical limit: surface station barometric range (up to ~3 km elevation)
    "wind_kmh": (0.0, 300.0),      # Physical limit: non-negative wind speed below extreme hurricane gusts
    "wind_dir_deg": (0.0, 360.0),  # Physical limit: compass azimuth degrees
    "rain_mm": (0.0, 100.0),       # Physical limit: non-negative 10-min rainfall below extreme cloudburst
    "ghi_wm2": (0.0, 1500.0),      # Physical limit: solar irradiance bounded by zero and solar constant + lensing
}

# Physical/meteorological minimum 10-minute jump magnitudes for single-sample error-code spikes
SPIKE_MIN_DIFF = {
    "temp_c": 20.0,       # Physical limit: air temperature jump >= 20 deg C in 10 min indicates error code
    "pressure_hpa": 15.0, # Physical limit: barometric jump >= 15 hPa in 10 min indicates error code
    "rh_pct": 40.0,       # Physical limit: humidity jump >= 40% in 10 min indicates error code
    "wind_kmh": 80.0,     # Physical limit: sustained 10-min wind speed jump >= 80 km/h indicates error code
    "ghi_wm2": 600.0,     # Physical limit: isolated single-step irradiance jump >= 600 W/m2 indicates error code
}

# Data-derived statistical & operational thresholds
SPIKE_SIGMA_MULT = 10.0         # Data-derived: 10x local MAD above surrounding median defines extreme isolated outlier
SPIKE_NEIGHBOR_SIGMA_MAX = 4.0  # Data-derived: adjacent readings within 4x local MAD confirm baseline recovery
STUCK_MIN_HOURS = 3.0           # Heuristic/operational: >= 3 hours of identical non-zero readings indicates frozen sensor
STEP_MIN_DELTA = {"pressure_hpa": 3.0, "temp_c": 5.0, "rh_pct": 15.0}  # Physical/operational: calibration-significant offset
STEP_SNR_MIN = 5.0              # Data-derived: persistent step magnitude >= 5x daily diff MAD-noise
WIND_SCALE_SNR_MIN = 2.5        # Data-derived: log-ratio step >= 2.5x daily diff MAD-noise
WIND_SCALE_BOUNDS = (0.6, 1.6)  # Physical/operational: calibration shift outside +/-40-60% sensitivity
RAIN_DUMP_MIN_DAY_MM = 10.0     # Operational heuristic: substantial single-day accumulation (> 10 mm) suspicious if dry elsewhere
RAIN_PEER_DRY_MAX_MM = 1.0      # Operational heuristic: peer network median <= 1 mm indicates dry regional day
RAIN_BURST_MIN_MM = 5.0         # Operational heuristic: 10-min dump spike >= 5 mm flags funnel clearing
RAIN_UNDERCOUNT_PEER_MIN_MM = 0.5  # Operational heuristic: backward scan threshold where peers clearly recorded rain
RAIN_LOCAL_DRY_MAX_MM = 0.1     # Operational heuristic: negligible/zero local daily rain during clogged period

Z_ODD_THRESHOLD = 4.0           # Data-derived: MAD-based robust |z| >= 4 isolates genuine tail events (~0.006% Gaussian)
EXCURSION_TAIL_Z = 2.0          # Data-derived: contiguous multi-day excursion envelope anchored at >= 2 SD
PEER_NOISE_MULT = 1.0           # Data-derived: peer move >= 1x peer's own robust MAD noise level within +-6 h
DIAG_PEER_NOISE_MULT = 1.5      # Data-derived: pre-fix diagnostic peer match threshold (>= 1.5x peer MAD)
PEER_MATCH_FRAC = 0.5           # Data-derived consensus: >= half of available unmasked peers moving together
PEER_MIN_COUNT = 2              # Data-derived minimum: at least 2 unmasked peers required for regional corroboration
CORR_MIN_PERIODS = 100          # Data-derived minimum overlapping samples for stable peer correlation
ROLLING_24H_MIN_PERIODS = 120   # Data-derived: >= 20h of 10-min readings per 24h window prevents edge aliasing
GHI_ZERO_FRAC_THRESH = 0.35     # Physical diurnal cycle: >35% zero values triggers daytime-only MAD estimation
GHI_DAYTIME_WM2 = 50.0          # Physical twilight cutoff: irradiance > 50 W/m2 isolates daytime active population
MERGE_KEEP_GAP_HOURS = 12       # Operational consolidation: merge keep anomalies within 12 h into one event
MERGE_FAULT_GAP_HOURS = 2       # Operational consolidation: merge adjacent sensor failure readings within 2 h
PEER_WINDOW_HOURS = 6           # Meteorological synoptic travel tolerance (+-6 h across ridge network)

GPS_MIN_FIXES = 5               # Operational minimum: >= 5 valid NMEA fixes for reliable position/offset estimate
GPS_DIST_KM_MAX = 1.0           # Physical metadata tolerance: position offset > 1 km indicates misrecorded coordinates
GPS_SPREAD_DEG_MAX = 0.05       # Physical precision limit: coordinate std < 0.05 deg confirms stable GPS lock
GPS_OFFSET_MIN_SEC = 120.0      # Operational tolerance: logger clock offset >= 2 min triggers clock check
SOLAR_OFFSET_MIN_H = 2.0        # Physical solar geometry: daily peak >= 2 h away from longitude solar noon
SOLAR_BAD_DAYS_MIN = 7          # Operational persistence: >= 7 days shifted confirms systematic clock offset (backup without GPS)

MAINT_WINDOW_DAYS = 1           # Operational correlation: match maintenance log within +-1 day of fault window
MAINT_WHOLE_PERIOD_FRAC = 0.8   # Operational exclusion: ignore maintenance attachment on whole-period flags (>= 80% duration)

OUTPUT_COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


# ==============================================================================
# SHARED STATISTICAL & CHANGEPOINT HELPERS
# ==============================================================================

def _robust_scale(s: pd.Series, min_s: float = 0.1, zero_guard: bool = True) -> float:
    """Compute MAD-based dispersion, optionally guarding skewed/zero-inflated series."""
    s_clean = s.dropna()
    if len(s_clean) < 10:
        return min_s

    if zero_guard and len(s_clean) >= 20 and (s_clean.abs() < 1e-6).mean() > GHI_ZERO_FRAC_THRESH:
        act = s_clean[s_clean.abs() >= 1e-6]
        if len(act) >= 20:
            s_clean = act

    med = float(s_clean.median())
    dev = (s_clean - med).abs()
    mad = float(dev.median())
    if mad == 0.0:
        nz = dev[dev > 0]
        mad = float(nz.median()) if not nz.empty else float(s_clean.std())

    mad_s = 1.4826 * mad
    if zero_guard and len(s_clean) >= 20:
        upper_s = float(s_clean.quantile(0.8413) - med)
        lower_s = float(med - s_clean.quantile(0.1587))
        return max(mad_s, (upper_s + lower_s) / 2.0, upper_s * 0.85, min_s)
    return max(mad_s, min_s)


def _decluster_peaks(
    scores: pd.Series, min_gap_hours: int, top_k: Optional[int] = None
) -> List[pd.Timestamp]:
    """Select peak timestamps separated by at least min_gap_hours ordered by magnitude."""
    ordered = scores.dropna().abs().sort_values(ascending=False)
    selected: List[pd.Timestamp] = []
    min_gap = pd.Timedelta(hours=min_gap_hours)
    for ts, _ in ordered.items():
        if all(abs(ts - prev) >= min_gap for prev in selected):
            selected.append(ts)
            if top_k is not None and len(selected) >= top_k:
                break
    return selected


def _find_best_l1_split(y: np.ndarray, min_seg: int) -> Optional[int]:
    """Return index maximizing two-segment L1 median fit improvement, or None."""
    n = len(y)
    if n < 2 * min_seg + 1:
        return None
    min_loss, best_k = float("inf"), None
    for k in range(min_seg, n - min_seg):
        loss = float(np.sum(np.abs(y[:k] - np.median(y[:k]))) + np.sum(np.abs(y[k:] - np.median(y[k:]))))
        if loss < min_loss:
            min_loss, best_k = loss, k
    return best_k


def _locate_changepoint_10m(
    series: pd.Series, coarse_agg: str = "median"
) -> Optional[Tuple[pd.Timestamp, float, float, float]]:
    """Find coarse 12h split and refine to 10-min index within +-12h; return (split_ts, snr, pre_med, post_med)."""
    resampled = series.resample("12h")
    d_res = (resampled.median() if coarse_agg == "median" else resampled.mean()).dropna()
    if len(d_res) < 24:
        return None

    y = d_res.to_numpy()
    best_k = _find_best_l1_split(y, min_seg=10)
    if best_k is None:
        return None

    m1 = float(np.median(y[:best_k]))
    m2 = float(np.median(y[best_k:]))
    diffs = np.diff(y)
    mad_diff = float(np.median(np.abs(diffs - np.median(diffs))))
    noise = max(1.4826 * mad_diff, 0.05)
    snr = abs(m2 - m1) / noise

    coarse_ts = d_res.index[best_k]
    sub_10m = series.loc[coarse_ts - pd.Timedelta(hours=12):coarse_ts + pd.Timedelta(hours=12)].dropna()
    best_step_ts = coarse_ts
    if len(sub_10m) >= 20:
        best_10k = _find_best_l1_split(sub_10m.values, min_seg=5)
        if best_10k is not None:
            best_step_ts = sub_10m.index[best_10k]

    return best_step_ts, snr, m1, m2


# ==============================================================================
# LOAD
# ==============================================================================

def parse_nmea_coord(val_str: str, hemi: str) -> Optional[float]:
    """Convert NMEA ddmm.mmmm coordinate to decimal degrees."""
    if not val_str or not hemi:
        return None
    try:
        v = float(val_str)
        deg = int(v // 100)
        minutes = v - (deg * 100)
        dec = deg + (minutes / 60.0)
        if hemi.upper() in ("S", "W"):
            dec = -dec
        return dec
    except (ValueError, TypeError):
        return None


def load_gps_file(filepath: str) -> pd.DataFrame:
    """Parse $GPRMC and $GPGGA records from an NMEA file."""
    records = []
    if not os.path.exists(filepath):
        return pd.DataFrame(columns=["logger_ts", "gps_ts", "status", "lat", "lon", "offset_sec"])

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            logger_ts_str, _, sentence = line.partition(",")
            sentence = sentence.strip()
            if not sentence.startswith("$"):
                continue

            parts = sentence.split("*")[0].split(",")
            sent_type = parts[0]

            if sent_type == "$GPRMC":
                if len(parts) < 10:
                    continue
                time_str, status = parts[1], parts[2]
                lat = parse_nmea_coord(parts[3], parts[4]) if status == "A" else np.nan
                lon = parse_nmea_coord(parts[5], parts[6]) if status == "A" else np.nan
                date_str = parts[9]

                gps_ts = pd.NaT
                if status == "A" and len(date_str) == 6 and len(time_str) >= 6:
                    gps_ts = pd.to_datetime(date_str + time_str[:6], format="%d%m%y%H%M%S", errors="coerce")

                log_ts = pd.to_datetime(logger_ts_str, errors="coerce")
                offset_sec = (log_ts - gps_ts).total_seconds() if (pd.notna(log_ts) and pd.notna(gps_ts)) else np.nan
                records.append({
                    "logger_ts": log_ts,
                    "gps_ts": gps_ts,
                    "status": status,
                    "lat": lat,
                    "lon": lon,
                    "offset_sec": offset_sec,
                    "sentence": "$GPRMC",
                })
            elif sent_type == "$GPGGA":
                if len(parts) < 10:
                    continue
                status = "A" if parts[6] not in ("", "0") else "V"
                lat = parse_nmea_coord(parts[2], parts[3]) if status == "A" else np.nan
                lon = parse_nmea_coord(parts[4], parts[5]) if status == "A" else np.nan
                altitude = float(parts[9]) if parts[9] else np.nan
                log_ts = pd.to_datetime(logger_ts_str, errors="coerce")
                records.append({
                    "logger_ts": log_ts,
                    "gps_ts": pd.NaT,
                    "status": status,
                    "lat": lat,
                    "lon": lon,
                    "offset_sec": np.nan,
                    "altitude": altitude,
                    "sentence": "$GPGGA",
                })

    if not records:
        return pd.DataFrame(columns=["logger_ts", "gps_ts", "status", "lat", "lon", "offset_sec"])
    return pd.DataFrame(records)


def load_maintenance_log(filepath: str) -> List[MaintenanceNote]:
    """Parse maintenance log markdown lines starting with YYYY-MM-DD Sxx text."""
    notes: List[MaintenanceNote] = []
    if not os.path.exists(filepath):
        return notes

    pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+([A-Za-z0-9_-]+)\s+(.*)$")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                notes.append(MaintenanceNote(date=m.group(1), station_id=m.group(2), text=m.group(3).strip()))
    return notes


def load_pack(pack_dir: str) -> DataPack:
    """Load an entire weather station data pack and validate required files exist."""
    if not os.path.isdir(pack_dir):
        raise FileNotFoundError(f"Pack folder does not exist or is not a directory: {pack_dir}")

    stations_path = os.path.join(pack_dir, "stations.csv")
    if not os.path.isfile(stations_path):
        raise FileNotFoundError(f"Missing required stations.csv in pack folder: {pack_dir}")

    data_dir = os.path.join(pack_dir, "data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Missing required data/ folder in pack folder: {pack_dir}")

    stations = pd.read_csv(stations_path)
    stations["station_id"] = stations["station_id"].astype(str)
    stations = stations.set_index("station_id", drop=False)

    data = {}
    for st_id in stations["station_id"]:
        st_file = os.path.join(data_dir, f"{st_id}.csv")
        if os.path.isfile(st_file):
            df = pd.read_csv(st_file)
            df["ts"] = pd.to_datetime(df["timestamp_utc"], errors="coerce")
            data[st_id] = df
        else:
            raise FileNotFoundError(f"Missing required station data CSV: {st_file}")

    gps = {}
    gps_dir = os.path.join(pack_dir, "gps")
    for st_id in stations["station_id"]:
        gps[st_id] = load_gps_file(os.path.join(gps_dir, f"{st_id}.nmea"))

    maintenance = load_maintenance_log(os.path.join(pack_dir, "maintenance_log.md"))
    return DataPack(pack_dir=pack_dir, stations=stations, data=data, gps=gps, maintenance=maintenance)


# ==============================================================================
# CHECKS
# ==============================================================================

def check_timestamps(pack: DataPack) -> List[Event]:
    """Check 1: Detect backwards timestamp jumps, missing reading gaps, and duplicate timestamps."""
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty or "timestamp_utc" not in df.columns:
            continue

        interval_min = float(pack.stations.loc[st_id, "logger_interval_min"])
        expected_step = pd.Timedelta(minutes=interval_min)
        avail_cols = [c for c in DATA_COLUMNS if c in df.columns]

        # 1. Duplicate timestamps
        dup_copy_mask = df.duplicated(subset=["timestamp_utc"], keep="first")
        if dup_copy_mask.any():
            dup_indices = df.index[dup_copy_mask].tolist()
            blocks = []
            curr_block = [dup_indices[0]]
            for idx in dup_indices[1:]:
                if idx == curr_block[-1] + 1:
                    curr_block.append(idx)
                else:
                    blocks.append(curr_block)
                    curr_block = [idx]
            blocks.append(curr_block)

            for blk in blocks:
                blk_df = df.loc[blk]
                start_ts = blk_df["timestamp_utc"].iloc[0]
                end_ts = blk_df["timestamp_utc"].iloc[-1]
                n_rows = len(blk)

                all_identical = True
                for idx in blk:
                    ts_val = df.loc[idx, "timestamp_utc"]
                    first_idx = df[df["timestamp_utc"] == ts_val].index[0]
                    if not df.loc[first_idx, avail_cols].equals(df.loc[idx, avail_cols]):
                        all_identical = False
                        break

                if all_identical:
                    events.append(Event(
                        station_id=st_id, channel="all", start_utc=str(start_ts), end_utc=str(end_ts),
                        issue="duplicate timestamps", action="correct",
                        note=f"{n_rows} duplicate readings with identical values from {start_ts} to {end_ts}; drop the duplicate copy.",
                        check_name="timestamps_duplicate"
                    ))
                else:
                    events.append(Event(
                        station_id=st_id, channel="all", start_utc=str(start_ts), end_utc=str(end_ts),
                        issue="conflicting duplicate timestamps", action="exclude",
                        note=f"{n_rows} duplicate readings with conflicting values from {start_ts} to {end_ts}; exclude conflicting records.",
                        check_name="timestamps_duplicate_conflicting"
                    ))

        # 2. Backwards jumps and data gaps
        d = df["ts"].diff()
        for idx in df.index[d < pd.Timedelta(0)].tolist():
            if dup_copy_mask.loc[idx]:
                continue
            prev_ts, curr_ts = df.loc[idx - 1, "timestamp_utc"], df.loc[idx, "timestamp_utc"]
            jump_min = (df.loc[idx - 1, "ts"] - df.loc[idx, "ts"]).total_seconds() / 60.0
            events.append(Event(
                station_id=st_id, channel="all", start_utc=str(prev_ts), end_utc=str(curr_ts),
                issue="backwards timestamp jump", action="exclude",
                note=f"Timestamp jumps backwards by {jump_min:.1f} minutes from {prev_ts} to {curr_ts}.",
                check_name="timestamps_backwards"
            ))

        for idx in df.index[d > expected_step].tolist():
            prev_ts, curr_ts = df.loc[idx - 1, "timestamp_utc"], df.loc[idx, "timestamp_utc"]
            delta = df.loc[idx, "ts"] - df.loc[idx - 1, "ts"]
            gap_hours = delta.total_seconds() / 3600.0
            missing = int(delta.total_seconds() // (interval_min * 60)) - 1
            events.append(Event(
                station_id=st_id, channel="all", start_utc=str(prev_ts), end_utc=str(curr_ts),
                issue="data gap", action="exclude",
                note=f"Data gap of {gap_hours:.1f} hours ({missing} missing readings at {interval_min:.0f} min interval) between {prev_ts} and {curr_ts}.",
                check_name="timestamps_gap"
            ))

    return events


def check_impossible_and_spikes(pack: DataPack) -> List[Event]:
    """Check 2: Flag physical-limit violations and isolated single-sample error-code spikes."""
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty:
            continue

        for col in DATA_COLUMNS:
            if col not in df.columns:
                continue
            vals = df[col].to_numpy(dtype=float)
            n = len(vals)
            if n < 7:
                continue

            flagged_indices = set()
            if col in PHYSICAL_LIMITS:
                low, high = PHYSICAL_LIMITS[col]
                bad_mask = (vals < low) | (vals > high)
                if bad_mask.any():
                    bad_indices = np.where(bad_mask)[0]
                    intervals = []
                    curr_start, curr_end = bad_indices[0], bad_indices[0]
                    for idx in bad_indices[1:]:
                        if idx <= curr_end + 12:  # Merge close violations within 2 h
                            curr_end = idx
                        else:
                            intervals.append((curr_start, curr_end))
                            curr_start, curr_end = idx, idx
                    intervals.append((curr_start, curr_end))

                    for s_idx, e_idx in intervals:
                        sub_slice = vals[s_idx:e_idx + 1]
                        viol_mask = (sub_slice < low) | (sub_slice > high)
                        cnt = int(np.sum(viol_mask))
                        v_min = float(np.nanmin(sub_slice[viol_mask]))
                        v_max = float(np.nanmax(sub_slice[viol_mask]))
                        flagged_indices.update(range(s_idx, e_idx + 1))
                        noun = "reading" if cnt == 1 else "readings"
                        events.append(Event(
                            station_id=st_id, channel=col,
                            start_utc=str(df.iloc[s_idx]["timestamp_utc"]),
                            end_utc=str(df.iloc[e_idx]["timestamp_utc"]),
                            issue="physical limit exceeded", action="exclude",
                            note=f"{cnt} {noun} outside physical limits [{low:.0f}, {high:.0f}] (min {v_min:.1f}, max {v_max:.1f}); exclude invalid sensor readings.",
                            check_name="physical_limit"
                        ))

            if col in SPIKE_MIN_DIFF:
                min_diff = SPIKE_MIN_DIFF[col]
                for i in range(3, n - 3):
                    if i in flagged_indices:
                        continue
                    surr = np.concatenate([vals[i - 3:i], vals[i + 1:i + 4]])
                    if np.isnan(surr).any() or np.isnan(vals[i]):
                        continue
                    med = float(np.median(surr))
                    mad = float(np.median(np.abs(surr - med)))
                    sigma = max(1.4826 * mad, 0.1)
                    diff = abs(vals[i] - med)

                    if diff >= min_diff and diff > SPIKE_SIGMA_MULT * sigma:
                        if abs(vals[i - 1] - med) < SPIKE_NEIGHBOR_SIGMA_MAX * sigma and abs(vals[i + 1] - med) < SPIKE_NEIGHBOR_SIGMA_MAX * sigma:
                            ts_str = str(df.iloc[i]["timestamp_utc"])
                            flagged_indices.add(i)
                            events.append(Event(
                                station_id=st_id, channel=col, start_utc=ts_str, end_utc=ts_str,
                                issue="isolated spike", action="exclude",
                                note=f"Isolated sensor spike of {vals[i]:.1f} deviates by {diff:.1f} from local median {med:.1f} (MAD {mad:.2f}); exclude reading.",
                                check_name="isolated_spike"
                            ))

    return events


def check_stuck_sensors(pack: DataPack) -> List[Event]:
    """Check 3: Detect long non-zero constant-value sensor freezes (>= 3 h), skipping rain_mm."""
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty:
            continue

        interval_min = float(pack.stations.loc[st_id, "logger_interval_min"])
        min_count = max(4, int(np.ceil(STUCK_MIN_HOURS * 60.0 / interval_min)))

        for col in DATA_COLUMNS:
            if col == "rain_mm" or col not in df.columns:
                continue

            vals = df[col]
            same = (vals == vals.shift(1)) & (vals != 0) & (pd.notna(vals))
            grp = (~same).cumsum()
            runs = same.groupby(grp).sum()

            for g, count in runs[runs >= min_count - 1].items():
                idx = df.index[grp == g]
                n = count + 1
                stuck_val = float(vals.loc[idx[0]])
                duration_h = n * interval_min / 60.0
                events.append(Event(
                    station_id=st_id, channel=col,
                    start_utc=str(df.loc[idx[0], "timestamp_utc"]),
                    end_utc=str(df.loc[idx[-1], "timestamp_utc"]),
                    issue="stuck sensor", action="exclude",
                    note=f"{n} consecutive identical readings of {stuck_val:.1f} ({duration_h:.1f} h) with zero variance; exclude stuck sensor readings.",
                    check_name="stuck_sensor"
                ))

    return events


def check_step_scale_changes(pack: DataPack) -> List[Event]:
    """Check 5: Detect persistent step or wind scale changes relative to correlated peers at 10-min precision."""
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    # 1. Additive step changes (pressure_hpa, temp_c, rh_pct)
    for ch in ["pressure_hpa", "temp_c", "rh_pct"]:
        series_dict = {
            s: pack.data[s].drop_duplicates("ts").set_index("ts")[ch]
            for s in stations if pack.data.get(s) is not None and not pack.data[s].empty and ch in pack.data[s].columns
        }
        if len(series_dict) < 3:
            continue
        wide = pd.DataFrame(series_dict)

        for s in stations:
            if s not in wide.columns:
                continue
            top_peers = wide.corr(min_periods=CORR_MIN_PERIODS)[s].drop(s).dropna().sort_values(ascending=False).head(3).index.tolist()
            if not top_peers:
                continue

            diff = wide[s] - wide[top_peers].median(axis=1)
            cp = _locate_changepoint_10m(diff, coarse_agg="median")
            if cp is None:
                continue
            best_step_ts, snr, m1, m2 = cp
            delta = m2 - m1

            if snr >= STEP_SNR_MIN and abs(delta) >= STEP_MIN_DELTA[ch]:
                last_ts = str(pack.data[s]["timestamp_utc"].iloc[-1])
                start_str = best_step_ts.strftime("%Y-%m-%d %H:%M")
                m_pre = float(np.median(diff.loc[:best_step_ts].dropna()))
                m_post = float(np.median(diff.loc[best_step_ts:].dropna()))
                delta_recomp = m_post - m_pre

                events.append(Event(
                    station_id=s, channel=ch, start_utc=start_str, end_utc=last_ts,
                    issue="step change", action="correct",
                    note=f"Persistent {ch} step of {delta_recomp:+.2f} relative to peers (SNR {snr:.1f}); subtract {delta_recomp:+.2f} from {ch} from {start_str} to {last_ts}.",
                    check_name="step_change"
                ))

    # 2. Wind speed multiplicative scale change (log ratio)
    series_dict_w = {
        s: pack.data[s].drop_duplicates("ts").set_index("ts")["wind_kmh"]
        for s in stations if pack.data.get(s) is not None and not pack.data[s].empty and "wind_kmh" in pack.data[s].columns
    }
    if len(series_dict_w) >= 3:
        wide_w = pd.DataFrame(series_dict_w)
        for s in stations:
            if s not in wide_w.columns:
                continue
            top_peers = wide_w.corr(min_periods=CORR_MIN_PERIODS)[s].drop(s).dropna().sort_values(ascending=False).head(3).index.tolist()
            if not top_peers:
                continue

            p_med = wide_w[top_peers].median(axis=1)
            valid = (wide_w[s] > 1.0) & (p_med > 1.0)
            log_r = np.log(wide_w.loc[valid, s] / p_med[valid])
            cp = _locate_changepoint_10m(log_r, coarse_agg="median")
            if cp is None:
                continue
            best_step_ts, snr, m1, m2 = cp
            scale = float(np.exp(m2) / np.exp(m1))

            if snr >= WIND_SCALE_SNR_MIN and (scale < WIND_SCALE_BOUNDS[0] or scale > WIND_SCALE_BOUNDS[1]):
                last_ts = str(pack.data[s]["timestamp_utc"].iloc[-1])
                start_str = best_step_ts.strftime("%Y-%m-%d %H:%M")
                log_pre = float(np.median(log_r.loc[:best_step_ts].dropna()))
                log_post = float(np.median(log_r.loc[best_step_ts:].dropna()))
                scale_recomp = float(np.exp(log_post) / np.exp(log_pre))
                mult_factor = 1.0 / scale_recomp

                events.append(Event(
                    station_id=s, channel="wind_kmh", start_utc=start_str, end_utc=last_ts,
                    issue="scale change", action="correct",
                    note=f"Persistent wind speed scale drop by factor of {scale_recomp:.2f} relative to peers; multiply wind_kmh by {mult_factor:.2f} from {start_str} to {last_ts}.",
                    check_name="scale_change"
                ))

    return events


def check_peer_comparison(pack: DataPack) -> List[Event]:
    """Check 4: Compare daily rain totals against peers to flag clog dumps and preceding undercounts."""
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    rain_series = {
        s: pack.data[s].drop_duplicates("ts").set_index("ts")["rain_mm"]
        for s in stations if pack.data.get(s) is not None and not pack.data[s].empty and "rain_mm" in pack.data[s].columns
    }
    if len(rain_series) < 3:
        return events

    wide_rain = pd.DataFrame(rain_series)
    daily_rain = wide_rain.resample("1D").sum()

    for s in stations:
        if s not in wide_rain.columns:
            continue
        peers = [p for p in stations if p != s and p in wide_rain.columns]
        peer_daily = daily_rain[peers].median(axis=1)

        for dt in daily_rain.index:
            if daily_rain.loc[dt, s] <= RAIN_DUMP_MIN_DAY_MM or peer_daily.loc[dt] > RAIN_PEER_DRY_MAX_MM:
                continue
            day_sub = wide_rain.loc[str(dt.date()), s]
            dump_indices = day_sub[day_sub >= RAIN_BURST_MIN_MM].index
            if len(dump_indices) == 0:
                continue

            end_ts = dump_indices[-1]
            dump_total = float(day_sub.loc[dump_indices[0]:end_ts].sum())

            curr_idx = list(daily_rain.index).index(dt)
            start_day = dt
            for k in range(curr_idx - 1, -1, -1):
                prev_d = daily_rain.index[k]
                if peer_daily.loc[prev_d] >= RAIN_UNDERCOUNT_PEER_MIN_MM and daily_rain.loc[prev_d, s] <= RAIN_LOCAL_DRY_MAX_MM:
                    start_day = prev_d
                else:
                    break

            peer_10m = wide_rain.loc[str(start_day.date()):, peers].sum(axis=1)
            rain_pts = peer_10m[peer_10m > 0]
            start_ts = rain_pts.index[0] if not rain_pts.empty else dump_indices[0]

            peer_totals = {p: float(wide_rain.loc[start_ts:end_ts, p].sum()) for p in peers}
            p_med = float(np.median(list(peer_totals.values())))
            p_min, p_max = float(np.min(list(peer_totals.values()))), float(np.max(list(peer_totals.values())))
            p_str = ", ".join(f"{p}: {tot:.1f} mm" for p, tot in sorted(peer_totals.items(), key=lambda x: x[1], reverse=True)[:3])

            events.append(Event(
                station_id=s, channel="rain_mm",
                start_utc=start_ts.strftime("%Y-%m-%d %H:%M"),
                end_utc=end_ts.strftime("%Y-%m-%d %H:%M"),
                issue="rain gauge clog and undercount", action="exclude",
                note=f"Rain gauge recorded 0.0 mm while peers recorded rain (median {p_med:.1f} mm, range {p_min:.1f} to {p_max:.1f} mm, top: {p_str}), followed by a {dump_total:.1f} mm trapped water dump; exclude clogged period.",
                check_name="rain_clog_dump"
            ))

    return events


def check_anomalies_with_peer_test(pack: DataPack, base_events: List[Event]) -> List[Event]:
    """Check 4b: Remove daily cycle, mask base faults, detect odd anomalies (|z| >= 4), and classify via peer test."""
    events: List[Event] = []
    stations = sorted(list(pack.stations.index))
    if len(stations) < 3:
        return events

    channels = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "ghi_wm2"]
    anom_wide: Dict[str, pd.DataFrame] = {}
    raw_wide: Dict[str, pd.DataFrame] = {}

    for ch in channels:
        anom_dict, raw_dict = {}, {}
        for st in stations:
            df = pack.data.get(st)
            if df is None or df.empty or ch not in df.columns:
                continue
            ser = df.drop_duplicates("ts").set_index("ts")[ch].astype(float).sort_index().resample("10min").mean()

            # Mask all intervals already flagged exclude/correct (except metadata & valid 1st duplicate copy)
            for ev in base_events:
                if ev.station_id != st or ev.channel == "metadata" or ev.issue == "duplicate timestamps":
                    continue
                if ev.channel == ch or ev.channel == "all":
                    s_t = pd.to_datetime(ev.start_utc, errors="coerce")
                    e_t = pd.to_datetime(ev.end_utc, errors="coerce")
                    if pd.notna(s_t) and pd.notna(e_t):
                        ser.loc[s_t:e_t] = np.nan

            raw_dict[st] = ser
            anom_dict[st] = ser - ser.groupby(ser.index.time).transform("median")

        if len(anom_dict) >= 3:
            raw_wide[ch] = pd.DataFrame(raw_dict)
            anom_wide[ch] = pd.DataFrame(anom_dict)

    det_labels = {
        "fast_3h": "rapid 3h anomaly change",
        "shift_24h": "24h mean shift",
        "excursion_24h": "multi-day 24h mean excursion",
    }

    for ch, df_a in anom_wide.items():
        corr_a = df_a.corr(min_periods=CORR_MIN_PERIODS)
        sig_fast = df_a - df_a.shift(18)
        pre24 = df_a.rolling("24h", min_periods=ROLLING_24H_MIN_PERIODS).mean()
        post24 = df_a[::-1].rolling("24h", min_periods=ROLLING_24H_MIN_PERIODS).mean()[::-1]
        sig_shift = post24 - pre24
        sig_exc = pre24

        chan_candidates = []
        for det_name, sig_df in [("fast_3h", sig_fast), ("shift_24h", sig_shift), ("excursion_24h", sig_exc)]:
            sig_stats = {}
            for st in df_a.columns:
                s = sig_df[st].dropna()
                sc = _robust_scale(s, min_s=0.1, zero_guard=True)
                if ch == "ghi_wm2" and det_name == "fast_3h":
                    day_sc = _robust_scale(df_a[st].where(raw_wide[ch][st] > GHI_DAYTIME_WM2).dropna(), min_s=0.1, zero_guard=True)
                    sc = max(sc, day_sc)
                sig_stats[st] = (float(s.median()) if not s.empty else 0.0, sc)

            for st in stations:
                if st not in sig_df.columns or sig_df[st].dropna().empty:
                    continue
                s = sig_df[st].dropna()
                med, sc = sig_stats[st]
                z = (s - med) / sc
                hits = z[z.abs() >= Z_ODD_THRESHOLD]
                if hits.empty:
                    continue

                for ts in _decluster_peaks(hits, min_gap_hours=MERGE_KEEP_GAP_HOURS, top_k=None):
                    zval = float(z.loc[ts])
                    val = float(s.loc[ts])
                    sign = 1.0 if zval > 0 else -1.0

                    if det_name == "fast_3h":
                        s_t, e_t = ts - pd.Timedelta(hours=3), ts
                    elif det_name == "shift_24h":
                        s_t, e_t = ts - pd.Timedelta(hours=12), ts + pd.Timedelta(hours=12)
                    else:
                        same = z[(sign * z) >= EXCURSION_TAIL_Z]
                        grp = (same.index.to_series().diff() > pd.Timedelta(hours=2)).cumsum()
                        blk = same.index[grp == grp.loc[ts]]
                        s_t, e_t = blk[0], blk[-1]

                    peers = corr_a[st].drop(st).dropna().sort_values(ascending=False).index.tolist()
                    avail_peers, matched_peers = [], []
                    for p in peers:
                        pw = sig_df[p].loc[ts - pd.Timedelta(hours=PEER_WINDOW_HOURS):ts + pd.Timedelta(hours=PEER_WINDOW_HOURS)].dropna()
                        if pw.empty:
                            continue
                        avail_peers.append(p)
                        pmed, psc = sig_stats[p]
                        pz_win = (pw - pmed) / psc
                        p_idx = pz_win.idxmax() if sign > 0 else pz_win.idxmin()
                        if sign * float(pz_win.loc[p_idx]) >= PEER_NOISE_MULT:
                            matched_peers.append((p, float(pw.loc[p_idx])))

                    corrob = len(avail_peers) >= PEER_MIN_COUNT and len(matched_peers) >= len(avail_peers) * PEER_MATCH_FRAC
                    chan_candidates.append({
                        "st": st, "det": det_name, "s_t": s_t, "e_t": e_t,
                        "val": val, "z": zval, "corrob": corrob,
                        "matched": matched_peers, "n_avail": len(avail_peers),
                    })

        by_st: Dict[str, List[dict]] = {}
        for c in chan_candidates:
            by_st.setdefault(c["st"], []).append(c)

        for st, lst in by_st.items():
            for outcome_flag in (True, False):
                sub = sorted([x for x in lst if x["corrob"] is outcome_flag], key=lambda x: x["s_t"])
                if not sub:
                    continue
                merged = [sub[0]]
                for nxt in sub[1:]:
                    if nxt["s_t"] <= merged[-1]["e_t"] + pd.Timedelta(hours=MERGE_KEEP_GAP_HOURS):
                        merged[-1]["e_t"] = max(merged[-1]["e_t"], nxt["e_t"])
                        if abs(nxt["z"]) > abs(merged[-1]["z"]):
                            merged[-1].update({k: nxt[k] for k in ("det", "val", "z", "matched", "n_avail")})
                    else:
                        merged.append(nxt)

                for m in merged:
                    s_str = m["s_t"].strftime("%Y-%m-%d %H:%M")
                    e_str = m["e_t"].strftime("%Y-%m-%d %H:%M")
                    desc = det_labels[m["det"]]
                    if m["corrob"]:
                        peer_str = ", ".join(f"{p}: {pv:+.2f}" for p, pv in m["matched"])
                        note = f"{ch} {desc} of {m['val']:+.2f} (z={m['z']:+.1f}) matches {len(m['matched'])} of {m['n_avail']} unmasked peers ({peer_str})."
                        events.append(Event(st, ch, s_str, e_str, f"real {desc}", "keep", note, f"anomaly_{m['det']}"))
                    else:
                        note = f"{ch} {desc} of {m['val']:+.2f} (z={m['z']:+.1f}) is uncorroborated ({len(m['matched'])} of {m['n_avail']} unmasked peers match); exclude anomalous interval."
                        events.append(Event(st, ch, s_str, e_str, f"uncorroborated {desc}", "exclude", note, f"anomaly_{m['det']}_uncorrob"))

    return events


def check_gps(pack: DataPack) -> List[Event]:
    """Check 6: Validate coordinates against GPS median (> 1 km mismatch) and detect clock offsets via GPS time."""
    events: List[Event] = []

    for st_id in pack.stations.index:
        gps_df = pack.gps.get(st_id)
        if gps_df is None or gps_df.empty:
            continue

        valid = gps_df[gps_df["status"] == "A"]
        if valid.empty:
            continue

        valid_coords = valid.dropna(subset=["lat", "lon"])
        if len(valid_coords) >= GPS_MIN_FIXES:
            med_lat, med_lon = float(np.median(valid_coords["lat"])), float(np.median(valid_coords["lon"]))
            std_lat, std_lon = float(np.std(valid_coords["lat"])), float(np.std(valid_coords["lon"]))
            meta_lat, meta_lon = float(pack.stations.loc[st_id, "lat"]), float(pack.stations.loc[st_id, "lon"])
            dist_km = float(np.hypot((med_lat - meta_lat) * 111.0, (med_lon - meta_lon) * 111.0 * np.cos(np.radians(meta_lat))))

            if dist_km > GPS_DIST_KM_MAX and std_lat < GPS_SPREAD_DEG_MAX and std_lon < GPS_SPREAD_DEG_MAX:
                df_s = pack.data.get(st_id)
                start_ts = str(df_s["timestamp_utc"].iloc[0]) if df_s is not None and not df_s.empty else "start"
                end_ts = str(df_s["timestamp_utc"].iloc[-1]) if df_s is not None and not df_s.empty else "end"
                events.append(Event(
                    station_id=st_id, channel="metadata", start_utc=start_ts, end_utc=end_ts,
                    issue="incorrect station coordinates", action="correct",
                    note=f"Median GPS coordinates ({med_lat:.4f}, {med_lon:.4f}) differ from stations.csv ({meta_lat:.4f}, {meta_lon:.4f}) by {dist_km:.2f} km; update stations.csv coordinates to lat={med_lat:.4f}, lon={med_lon:.4f}.",
                    check_name="gps_metadata_coords"
                ))

        valid_offsets = valid.dropna(subset=["offset_sec"])
        bad_offsets = valid_offsets[valid_offsets["offset_sec"].abs() >= GPS_OFFSET_MIN_SEC] if not valid_offsets.empty else valid_offsets
        if len(bad_offsets) >= GPS_MIN_FIXES:
            med_offset_sec = float(bad_offsets["offset_sec"].median())
            med_offset_min = med_offset_sec / 60.0
            shift_fix_hours = -round(med_offset_sec / 3600.0)

            df_s = pack.data.get(st_id)
            if df_s is not None and not df_s.empty:
                back_jumps = df_s[df_s["ts"].diff() < pd.Timedelta(0)]
                start_ts = str(back_jumps["timestamp_utc"].iloc[0]) if not back_jumps.empty else str(df_s.loc[df_s["ts"] >= bad_offsets["logger_ts"].iloc[0], "timestamp_utc"].iloc[0])
                end_ts = str(df_s["timestamp_utc"].iloc[-1])
                events.append(Event(
                    station_id=st_id, channel="all", start_utc=start_ts, end_utc=end_ts,
                    issue="clock offset", action="correct",
                    note=f"Logger clock offset by {med_offset_min:.1f} min ({med_offset_min/60.0:+.1f} h) relative to GPS; correct by adding {shift_fix_hours} hours to timestamps from {start_ts} to {end_ts}.",
                    check_name="gps_clock_offset"
                ))

    return events


def check_solar_noon(pack: DataPack) -> List[Event]:
    """Check 7: Backup clock-offset check comparing daily peak GHI against longitude-derived solar noon."""
    events: List[Event] = []

    for st_id in pack.stations.index:
        gps_df = pack.gps.get(st_id)
        has_gps_clock = False
        if gps_df is not None and not gps_df.empty:
            valid_gps = gps_df[gps_df["status"] == "A"]
            if (valid_gps["offset_sec"].abs() >= GPS_OFFSET_MIN_SEC).sum() >= GPS_MIN_FIXES:
                has_gps_clock = True

        df_s = pack.data.get(st_id)
        if has_gps_clock or df_s is None or df_s.empty or "ghi_wm2" not in df_s.columns:
            continue

        df_clean = df_s.drop_duplicates("ts").set_index("ts")
        exp_noon_utc = 12.0 - float(pack.stations.loc[st_id, "lon"]) / 15.0
        daily_peaks = df_clean["ghi_wm2"].groupby(df_clean.index.date).idxmax()
        offsets = daily_peaks.map(lambda t: t.hour + t.minute / 60.0) - exp_noon_utc

        bad_days = offsets[offsets.abs() >= SOLAR_OFFSET_MIN_H]
        if len(bad_days) >= SOLAR_BAD_DAYS_MIN:
            med_shift = float(bad_days.median())
            shift_hours = round(med_shift)
            start_date, end_date = bad_days.index[0].strftime("%Y-%m-%d"), bad_days.index[-1].strftime("%Y-%m-%d")
            events.append(Event(
                station_id=st_id, channel="all",
                start_utc=f"{start_date} 00:00", end_utc=f"{end_date} 23:50",
                issue="clock offset", action="correct",
                note=f"Solar noon peak is shifted by {med_shift:.1f} h from expected noon {exp_noon_utc:.2f} UTC; correct by adding {-shift_hours} hours to timestamps from {start_date} to {end_date}.",
                check_name="solar_noon_clock"
            ))

    return events


def check_maintenance_log(pack: DataPack, events: List[Event]) -> List[Event]:
    """Check 8: Attach channel-relevant non-routine volunteer maintenance notes within +-1 day of non-whole-period flags."""
    if not pack.maintenance:
        return events

    channel_keywords = {
        "pressure": ["pressure_hpa"], "board": ["pressure_hpa"], "humidity": ["rh_pct"],
        "anemometer": ["wind_kmh"], "cups": ["wind_kmh"], "rain": ["rain_mm"],
        "funnel": ["rain_mm"], "clock": ["all"], "battery": ["all"], "reboot": ["all"],
        "sim": ["all"], "website": ["all"], "twice": ["all"],
    }
    skip_phrases = ["nothing to report", "all good", "routine check", "routine inspection", "snowed in", "repainted", "painted the fence"]

    for ev in events:
        if not ev.station_id or ev.channel == "metadata":
            continue
        ev_start = pd.to_datetime(ev.start_utc, errors="coerce")
        ev_end = pd.to_datetime(ev.end_utc, errors="coerce")
        if pd.isna(ev_start) or pd.isna(ev_end):
            continue

        df_s = pack.data.get(ev.station_id)
        if df_s is not None and not df_s.empty:
            total_dur = (df_s["ts"].iloc[-1] - df_s["ts"].iloc[0]).total_seconds()
            if total_dur > 0 and (ev_end - ev_start).total_seconds() >= MAINT_WHOLE_PERIOD_FRAC * total_dur:
                continue

        win_start = (ev_start - pd.Timedelta(days=MAINT_WINDOW_DAYS)).date()
        win_end = (ev_end + pd.Timedelta(days=MAINT_WINDOW_DAYS)).date()

        matched_texts = []
        for m in pack.maintenance:
            if m.station_id != ev.station_id:
                continue
            text_lower = m.text.lower()
            if any(sp in text_lower for sp in skip_phrases):
                continue
            m_date = pd.to_datetime(m.date).date()
            if win_start <= m_date <= win_end and any(kw in text_lower and ev.channel in chans for kw, chans in channel_keywords.items()):
                matched_texts.append(f"(maintenance log on {m.date}: '{m.text.replace(chr(34), chr(39)).rstrip('.')}')")

        if matched_texts:
            ev.note = f"{ev.note.rstrip('.')} {'; '.join(matched_texts)}."

    return events


# ==============================================================================
# DECIDE
# ==============================================================================

def decide_flags(pack: DataPack, events: List[Event]) -> List[Event]:
    """Consolidate overlapping events, enforce one-sentence formatting, and sort flags deterministically."""
    if not events:
        return []

    by_st_ch: Dict[Tuple[str, str], List[Event]] = {}
    for ev in events:
        by_st_ch.setdefault((ev.station_id, ev.channel), []).append(ev)

    consolidated: List[Event] = []
    for (_, _), group in by_st_ch.items():
        clock_events = [e for e in group if e.issue == "clock offset" and e.action == "correct"]
        if clock_events:
            keep_in_all = [clock_events[0]]
            for e in group:
                if e.issue == "data gap" or (e.issue == "duplicate timestamps" and e.action == "correct"):
                    keep_in_all.append(e)
            group = keep_in_all

        group.sort(key=lambda x: str(x.start_utc))
        merged_group: List[Event] = []
        curr = group[0]

        for nxt in group[1:]:
            c_end = pd.to_datetime(curr.end_utc, errors="coerce")
            n_start = pd.to_datetime(nxt.start_utc, errors="coerce")
            n_end = pd.to_datetime(nxt.end_utc, errors="coerce")
            gap_limit = pd.Timedelta(hours=MERGE_KEEP_GAP_HOURS if curr.action == "keep" else MERGE_FAULT_GAP_HOURS)

            if pd.notna(c_end) and pd.notna(n_start) and n_start <= c_end + gap_limit and curr.action == nxt.action:
                curr.end_utc = max(c_end, n_end).strftime("%Y-%m-%d %H:%M")
                if curr.issue != nxt.issue and ("physical limit" in curr.issue or "stuck" in curr.issue):
                    curr.issue = "sensor failure"
                if len(nxt.note) > len(curr.note):
                    curr.note = nxt.note
            else:
                merged_group.append(curr)
                curr = nxt
        merged_group.append(curr)
        consolidated.extend(merged_group)

    for ev in consolidated:
        cleaned = " ".join(ev.note.split()).strip()
        ev.note = cleaned if cleaned.endswith(".") else f"{cleaned}."

    consolidated.sort(key=lambda x: (x.station_id, x.start_utc, x.channel))
    return consolidated


# ==============================================================================
# WRITE
# ==============================================================================

def format_utc(dt_val) -> str:
    """Ensure timestamp is strictly formatted as YYYY-MM-DD HH:MM."""
    ts = pd.to_datetime(dt_val, errors="coerce")
    return str(dt_val) if pd.isna(ts) else ts.strftime("%Y-%m-%d %H:%M")


def write_flags(flags: List[Event], output_path: str = "flags.csv") -> None:
    """Write consolidated flags list to CSV with exact required columns."""
    rows = [
        {
            "station_id": ev.station_id,
            "channel": ev.channel,
            "start_utc": format_utc(ev.start_utc),
            "end_utc": format_utc(ev.end_utc),
            "issue": ev.issue,
            "action": ev.action,
            "note": ev.note,
        }
        for ev in flags
    ]
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

    for attempt in range(10):
        try:
            temp_path = f"{output_path}.tmp.{os.getpid()}"
            df.to_csv(temp_path, index=False)
            os.replace(temp_path, output_path)
            break
        except (PermissionError, OSError):
            time.sleep(0.5)
            if attempt == 9:
                df.to_csv(output_path, index=False)


# ==============================================================================
# DIAGNOSIS
# ==============================================================================

def diagnose_pack(pack: DataPack) -> None:
    """Print top 10 candidate events before peer test for every channel, station, and detector."""
    stations = sorted(list(pack.stations.index))
    channels = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "rain_mm", "ghi_wm2"]

    print(f"{'station':<8} {'channel':<13} {'detector':<14} {'start_utc':<17} {'size_units':>11} {'robust_z':>9} {'peers_+-6h':>11}")
    print("-" * 89)

    for ch in channels:
        s_dict = {
            st: pack.data[st].drop_duplicates("ts").set_index("ts")[ch].astype(float).sort_index().resample("10min").mean()
            for st in stations if pack.data.get(st) is not None and not pack.data[st].empty and ch in pack.data[st].columns
        }
        if not s_dict:
            continue
        df_ch = pd.DataFrame(s_dict)

        sig_a = df_ch.rolling("3h", min_periods=6).sum() if ch == "rain_mm" else df_ch - df_ch.shift(18)
        pre_24 = df_ch.rolling("24h", min_periods=ROLLING_24H_MIN_PERIODS).mean()
        post_24 = df_ch[::-1].rolling("24h", min_periods=ROLLING_24H_MIN_PERIODS).mean()[::-1]
        sig_b = post_24 - pre_24
        sig_c = pre_24 - pre_24.median()

        for det_name, sig_df, start_offset in [
            ("fast_3h", sig_a, pd.Timedelta(hours=3)),
            ("shift_24h", sig_b, pd.Timedelta(0)),
            ("excursion_24h", sig_c, pd.Timedelta(0)),
        ]:
            z_df = pd.DataFrame(index=sig_df.index, columns=sig_df.columns, dtype=float)
            for st in sig_df.columns:
                s = sig_df[st]
                med = float(s.dropna().median()) if not s.dropna().empty else 0.0
                z_df[st] = (s - med) / _robust_scale(s, min_s=1e-6, zero_guard=False)

            for st in stations:
                if st not in sig_df.columns:
                    continue
                other = [p for p in stations if p != st and p in z_df.columns]
                for ts in _decluster_peaks(z_df[st], min_gap_hours=24, top_k=10):
                    unit_val, z_val = float(sig_df.loc[ts, st]), float(z_df.loc[ts, st])
                    sign = 1.0 if z_val >= 0 else -1.0
                    w_start, w_end = ts - pd.Timedelta(hours=PEER_WINDOW_HOURS), ts + pd.Timedelta(hours=PEER_WINDOW_HOURS)

                    k_match = 0
                    for p in other:
                        pw = z_df.loc[w_start:w_end, p].dropna()
                        if not pw.empty and sign * float(pw.max() if sign > 0 else pw.min()) >= DIAG_PEER_NOISE_MULT:
                            k_match += 1

                    start_str = (ts - start_offset).strftime("%Y-%m-%d %H:%M")
                    print(f"{st:<8} {ch:<13} {det_name:<14} {start_str:<17} {unit_val:>+11.2f} {z_val:>+9.2f} {f'{k_match} of {len(other)}':>11}")


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    """Entry point for running quality-control checks or diagnosis on a weather data pack."""
    if len(sys.argv) < 2:
        print("Usage: python checker.py <pack_folder> [--diagnose]", file=sys.stderr)
        sys.exit(1)

    pack_dir = sys.argv[1]
    diagnose_mode = "--diagnose" in sys.argv[2:]

    try:
        pack = load_pack(pack_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Error loading pack '{pack_dir}': {exc}", file=sys.stderr)
        sys.exit(1)

    if diagnose_mode:
        diagnose_pack(pack)
        return

    raw_events: List[Event] = []
    raw_events.extend(check_timestamps(pack))
    raw_events.extend(check_impossible_and_spikes(pack))
    raw_events.extend(check_stuck_sensors(pack))
    raw_events.extend(check_peer_comparison(pack))
    raw_events.extend(check_step_scale_changes(pack))
    raw_events.extend(check_gps(pack))
    raw_events.extend(check_solar_noon(pack))

    raw_events.extend(check_anomalies_with_peer_test(pack, raw_events))

    events_with_maint = check_maintenance_log(pack, raw_events)
    final_flags = decide_flags(pack, events_with_maint)
    write_flags(final_flags, "flags.csv")


if __name__ == "__main__":
    main()
