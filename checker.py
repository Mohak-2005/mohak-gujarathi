"""Weather-station data pack quality-control checker.

Usage: python checker.py <pack_folder>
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
# DATA STRUCTURES & CONSTANTS
# ==============================================================================

@dataclass
class MaintenanceNote:
    date: str  # YYYY-MM-DD
    station_id: str
    text: str


@dataclass
class DataPack:
    pack_dir: str
    stations: pd.DataFrame
    data: Dict[str, pd.DataFrame]
    gps: Dict[str, pd.DataFrame]
    maintenance: List[MaintenanceNote]


@dataclass
class Event:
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

# Physical limits with meteorological rationale
PHYSICAL_LIMITS = {
    # Relative humidity physically cannot exceed 100% or be negative
    "rh_pct": (0.0, 100.0),
    # Terrestrial air temperature bounds in deg C; outside this range denotes sensor failure
    "temp_c": (-60.0, 60.0),
    # Meteorological station pressure bounds in hPa (highest sea-level ~1085 hPa, 3000m ~700 hPa)
    "pressure_hpa": (500.0, 1100.0),
    # Wind speed cannot be negative or exceed extreme storm winds (300 km/h)
    "wind_kmh": (0.0, 300.0),
    # Wind direction must be compass degrees [0, 360]
    "wind_dir_deg": (0.0, 360.0),
    # 10-minute rain accumulation cannot be negative or exceed extreme cloudburst (100 mm)
    "rain_mm": (0.0, 100.0),
    # Solar irradiance cannot be negative or exceed top-of-atmosphere constant + cloud lensing (1500 W/m2)
    "ghi_wm2": (0.0, 1500.0),
}

# Maximum meteorologically plausible 10-minute jumps for isolated single-reading spike detection
SPIKE_MIN_DIFF = {
    # In 10 minutes, air temperature cannot physically jump by 20 deg C
    "temp_c": 20.0,
    # In 10 minutes, atmospheric pressure cannot physically jump by 15 hPa
    "pressure_hpa": 15.0,
    # In 10 minutes, relative humidity cannot physically jump by 40 %
    "rh_pct": 40.0,
    # In 10 minutes, sustained wind speed cannot jump by 80 km/h unless an error code
    "wind_kmh": 80.0,
    # In 10 minutes, global horizontal irradiance jump cannot exceed 600 W/m2 in isolation
    "ghi_wm2": 600.0,
}

OUTPUT_COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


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

            # Strip checksum
            body = sentence.split("*")[0]
            parts = body.split(",")
            sent_type = parts[0]

            if sent_type == "$GPRMC":
                # $GPRMC,hhmmss.ss,status,ddmm.mmmm,N/S,dddmm.mmmm,E/W,speed,track,ddmmyy,...
                if len(parts) < 10:
                    continue
                time_str = parts[1]
                status = parts[2]
                lat_str = parts[3]
                lat_hemi = parts[4]
                lon_str = parts[5]
                lon_hemi = parts[6]
                date_str = parts[9]

                lat = parse_nmea_coord(lat_str, lat_hemi) if status == "A" else np.nan
                lon = parse_nmea_coord(lon_str, lon_hemi) if status == "A" else np.nan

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
                # $GPGGA,hhmmss.ss,ddmm.mmmm,N/S,dddmm.mmmm,E/W,fix_quality,num_sats,hdop,altitude,M,...
                if len(parts) < 10:
                    continue
                time_str = parts[1]
                lat_str = parts[2]
                lat_hemi = parts[3]
                lon_str = parts[4]
                lon_hemi = parts[5]
                fix_quality = parts[6]
                altitude = float(parts[9]) if parts[9] else np.nan

                status = "A" if fix_quality not in ("", "0") else "V"
                lat = parse_nmea_coord(lat_str, lat_hemi) if status == "A" else np.nan
                lon = parse_nmea_coord(lon_str, lon_hemi) if status == "A" else np.nan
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
    """Parse maintenance log markdown if present."""
    notes = []
    if not os.path.exists(filepath):
        return notes

    # Lines starting "YYYY-MM-DD  Sxx  free text"
    pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+([A-Za-z0-9_-]+)\s+(.*)$")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                notes.append(MaintenanceNote(
                    date=m.group(1),
                    station_id=m.group(2),
                    text=m.group(3).strip()
                ))
    return notes


def load_pack(pack_dir: str) -> DataPack:
    """Load an entire weather station data pack."""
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
        gps_file = os.path.join(gps_dir, f"{st_id}.nmea")
        gps[st_id] = load_gps_file(gps_file)

    maint_path = os.path.join(pack_dir, "maintenance_log.md")
    maintenance = load_maintenance_log(maint_path)

    return DataPack(
        pack_dir=pack_dir,
        stations=stations,
        data=data,
        gps=gps,
        maintenance=maintenance
    )


# ==============================================================================
# CHECKS
# ==============================================================================

def check_timestamps(pack: DataPack) -> List[Event]:
    """Check 1: Timestamps.
    Detects backwards jumps, data gaps vs logger_interval_min, and duplicate timestamps.
    Identical duplicate values -> correct by dropping copy.
    Conflicting values -> exclude.
    """
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty or "timestamp_utc" not in df.columns:
            continue

        interval_min = float(pack.stations.loc[st_id, "logger_interval_min"])
        expected_step = pd.Timedelta(minutes=interval_min)
        avail_cols = [c for c in DATA_COLUMNS if c in df.columns]

        # 1. Check duplicate timestamps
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
                    first_vals = df.loc[first_idx, avail_cols]
                    dup_vals = df.loc[idx, avail_cols]
                    if not first_vals.equals(dup_vals):
                        all_identical = False
                        break

                if all_identical:
                    events.append(Event(
                        station_id=st_id,
                        channel="all",
                        start_utc=str(start_ts),
                        end_utc=str(end_ts),
                        issue="duplicate timestamps",
                        action="correct",
                        note=f"{n_rows} duplicate readings with identical values from {start_ts} to {end_ts}; drop the duplicate copy.",
                        check_name="timestamps_duplicate"
                    ))
                else:
                    events.append(Event(
                        station_id=st_id,
                        channel="all",
                        start_utc=str(start_ts),
                        end_utc=str(end_ts),
                        issue="conflicting duplicate timestamps",
                        action="exclude",
                        note=f"{n_rows} duplicate readings with conflicting values from {start_ts} to {end_ts}; exclude conflicting records.",
                        check_name="timestamps_duplicate_conflicting"
                    ))

        # 2. Check backwards jumps
        ts_series = df["ts"]
        d = ts_series.diff()
        backwards_indices = df.index[d < pd.Timedelta(0)].tolist()
        for idx in backwards_indices:
            if dup_copy_mask.loc[idx]:
                continue

            prev_ts = df.loc[idx - 1, "timestamp_utc"]
            curr_ts = df.loc[idx, "timestamp_utc"]
            jump_sec = (df.loc[idx - 1, "ts"] - df.loc[idx, "ts"]).total_seconds()
            jump_min = jump_sec / 60.0

            events.append(Event(
                station_id=st_id,
                channel="all",
                start_utc=str(prev_ts),
                end_utc=str(curr_ts),
                issue="backwards timestamp jump",
                action="exclude",
                note=f"Timestamp jumps backwards by {jump_min:.1f} minutes from {prev_ts} to {curr_ts}.",
                check_name="timestamps_backwards"
            ))

        # 3. Check gaps: where step > expected_step
        gap_indices = df.index[d > expected_step].tolist()
        for idx in gap_indices:
            prev_ts = df.loc[idx - 1, "timestamp_utc"]
            curr_ts = df.loc[idx, "timestamp_utc"]
            delta = df.loc[idx, "ts"] - df.loc[idx - 1, "ts"]
            gap_hours = delta.total_seconds() / 3600.0
            missing_readings = int(delta.total_seconds() // (interval_min * 60)) - 1

            events.append(Event(
                station_id=st_id,
                channel="all",
                start_utc=str(prev_ts),
                end_utc=str(curr_ts),
                issue="data gap",
                action="exclude",
                note=f"Data gap of {gap_hours:.1f} hours ({missing_readings} missing readings at {interval_min:.0f} min interval) between {prev_ts} and {curr_ts}.",
                check_name="timestamps_gap"
            ))

    return events


def check_impossible_and_spikes(pack: DataPack) -> List[Event]:
    """Check 2: Impossible values and isolated error-code spikes.
    Physical limits (e.g. rh_pct > 100) and isolated single readings far outside neighbours using median/MAD.
    """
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

            # 1. Physical limits
            if col in PHYSICAL_LIMITS:
                low, high = PHYSICAL_LIMITS[col]
                bad_mask = (vals < low) | (vals > high)
                if bad_mask.any():
                    bad_indices = np.where(bad_mask)[0]
                    intervals = []
                    curr_start = bad_indices[0]
                    curr_end = bad_indices[0]
                    for idx in bad_indices[1:]:
                        if idx <= curr_end + 12:  # merge close violations within 2h
                            curr_end = idx
                        else:
                            intervals.append((curr_start, curr_end))
                            curr_start = idx
                            curr_end = idx
                    intervals.append((curr_start, curr_end))

                    for s_idx, e_idx in intervals:
                        sub_slice = vals[s_idx:e_idx + 1]
                        viol_mask = (sub_slice < low) | (sub_slice > high)
                        cnt = int(np.sum(viol_mask))
                        v_min = float(np.nanmin(sub_slice[viol_mask]))
                        v_max = float(np.nanmax(sub_slice[viol_mask]))
                        start_ts = df.iloc[s_idx]["timestamp_utc"]
                        end_ts = df.iloc[e_idx]["timestamp_utc"]
                        for i in range(s_idx, e_idx + 1):
                            flagged_indices.add(i)

                        noun = "reading" if cnt == 1 else "readings"
                        events.append(Event(
                            station_id=st_id,
                            channel=col,
                            start_utc=str(start_ts),
                            end_utc=str(end_ts),
                            issue="physical limit exceeded",
                            action="exclude",
                            note=f"{cnt} {noun} outside physical limits [{low:.0f}, {high:.0f}] (min {v_min:.1f}, max {v_max:.1f}); exclude invalid sensor readings.",
                            check_name="physical_limit"
                        ))

            # 2. Isolated error-code spikes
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

                    if diff >= min_diff and diff > 10.0 * sigma:
                        if abs(vals[i - 1] - med) < 4.0 * sigma and abs(vals[i + 1] - med) < 4.0 * sigma:
                            ts_str = df.iloc[i]["timestamp_utc"]
                            flagged_indices.add(i)
                            events.append(Event(
                                station_id=st_id,
                                channel=col,
                                start_utc=str(ts_str),
                                end_utc=str(ts_str),
                                issue="isolated spike",
                                action="exclude",
                                note=f"Isolated sensor spike of {vals[i]:.1f} deviates by {diff:.1f} from local median {med:.1f} (MAD {mad:.2f}); exclude reading.",
                                check_name="isolated_spike"
                            ))

    return events


def check_stuck_sensors(pack: DataPack) -> List[Event]:
    """Check 3: Stuck sensor.
    Long run of identical NON-ZERO readings (>= about 3 h).
    Ignores zero runs (rain, night sunlight, calm wind) and ignores rain_mm.
    """
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty:
            continue

        interval_min = float(pack.stations.loc[st_id, "logger_interval_min"])
        min_count = max(4, int(np.ceil(180.0 / interval_min)))  # >= 3 hours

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
                start_ts = df.loc[idx[0], "timestamp_utc"]
                end_ts = df.loc[idx[-1], "timestamp_utc"]
                duration_h = n * interval_min / 60.0

                events.append(Event(
                    station_id=st_id,
                    channel=col,
                    start_utc=str(start_ts),
                    end_utc=str(end_ts),
                    issue="stuck sensor",
                    action="exclude",
                    note=f"{n} consecutive identical readings of {stuck_val:.1f} ({duration_h:.1f} h) with zero variance; exclude stuck sensor readings.",
                    check_name="stuck_sensor"
                ))

    return events


def check_step_scale_changes(pack: DataPack) -> List[Event]:
    """Check 5: Step / scale changes.
    Persistent changes (>= 24 h) in station-minus-peers series, or in the log ratio for wind.
    Derives the exact offset or scale factor after the step.
    """
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    # 1. Additive channels: pressure_hpa, temp_c, rh_pct
    for ch in ["pressure_hpa", "temp_c", "rh_pct"]:
        series_dict = {}
        for s in stations:
            df_s = pack.data.get(s)
            if df_s is not None and not df_s.empty and ch in df_s.columns:
                series_dict[s] = df_s.drop_duplicates("ts").set_index("ts")[ch]
        if len(series_dict) < 3:
            continue
        wide = pd.DataFrame(series_dict)

        for s in stations:
            if s not in wide.columns:
                continue
            corr = wide.corr(min_periods=100)[s].drop(s).dropna().sort_values(ascending=False)
            top_peers = corr.head(3).index.tolist()
            if not top_peers:
                continue

            peer_ref = wide[top_peers].median(axis=1)
            diff = wide[s] - peer_ref
            d_res = diff.resample("12h").median().dropna()
            if len(d_res) < 24:
                continue

            y = d_res.to_numpy()
            n = len(y)
            min_loss, best_k = float("inf"), None
            for k in range(10, n - 10):
                loss = np.sum(np.abs(y[:k] - np.median(y[:k]))) + np.sum(np.abs(y[k:] - np.median(y[k:])))
                if loss < min_loss:
                    min_loss, best_k = loss, k

            if best_k is None:
                continue

            m1 = float(np.median(y[:best_k]))
            m2 = float(np.median(y[best_k:]))
            delta = m2 - m1

            diffs = np.diff(y)
            mad_diff = float(np.median(np.abs(diffs - np.median(diffs))))
            noise = max(1.4826 * mad_diff, 0.05)
            snr = abs(delta) / noise

            min_step_thresh = 3.0 if ch == "pressure_hpa" else (5.0 if ch == "temp_c" else 15.0)
            if snr >= 5.0 and abs(delta) >= min_step_thresh:
                coarse_ts = d_res.index[best_k]
                search_start = coarse_ts - pd.Timedelta(hours=12)
                search_end = coarse_ts + pd.Timedelta(hours=12)
                # Search for best split within +-12 h on the 10-minute peer-difference series
                sub_10m = diff.loc[search_start:search_end].dropna()

                best_step_ts = coarse_ts
                if len(sub_10m) >= 20:
                    y10 = sub_10m.values
                    min_10_loss, best_10k = float("inf"), None
                    for k10 in range(5, len(y10) - 5):
                        loss10 = np.sum(np.abs(y10[:k10] - np.median(y10[:k10]))) + np.sum(np.abs(y10[k10:] - np.median(y10[k10:])))
                        if loss10 < min_10_loss:
                            min_10_loss, best_10k = loss10, k10
                    if best_10k is not None:
                        # start_utc = first reading after the split
                        best_step_ts = sub_10m.index[best_10k]

                df_s = pack.data[s]
                last_ts = df_s["timestamp_utc"].iloc[-1]
                start_ts_str = best_step_ts.strftime("%Y-%m-%d %H:%M")

                # Recompute exact delta offset from the 10-minute series after best_step_ts
                m_pre = float(np.median(diff.loc[:best_step_ts].dropna()))
                m_post = float(np.median(diff.loc[best_step_ts:].dropna()))
                delta_recomputed = m_post - m_pre

                events.append(Event(
                    station_id=s,
                    channel=ch,
                    start_utc=start_ts_str,
                    end_utc=str(last_ts),
                    issue="step change",
                    action="correct",
                    note=f"Persistent {ch} step of {delta_recomputed:+.2f} relative to peers (SNR {snr:.1f}); subtract {delta_recomputed:+.2f} from {ch} from {start_ts_str} to {last_ts}.",
                    check_name="step_change"
                ))

    # 2. Wind scale change (log ratio)
    series_dict_w = {}
    for s in stations:
        df_s = pack.data.get(s)
        if df_s is not None and not df_s.empty and "wind_kmh" in df_s.columns:
            series_dict_w[s] = df_s.drop_duplicates("ts").set_index("ts")["wind_kmh"]
    if len(series_dict_w) >= 3:
        wide_w = pd.DataFrame(series_dict_w)
        for s in stations:
            if s not in wide_w.columns:
                continue
            corr = wide_w.corr(min_periods=100)[s].drop(s).dropna().sort_values(ascending=False)
            top_peers = corr.head(3).index.tolist()
            if not top_peers:
                continue

            p_med = wide_w[top_peers].median(axis=1)
            valid = (wide_w[s] > 1.0) & (p_med > 1.0)
            log_r = np.log(wide_w.loc[valid, s] / p_med[valid])
            d_res = log_r.resample("12h").median().dropna()
            if len(d_res) < 24:
                continue

            y = d_res.to_numpy()
            n = len(y)
            min_loss, best_k = float("inf"), None
            for k in range(10, n - 10):
                loss = np.sum(np.abs(y[:k] - np.median(y[:k]))) + np.sum(np.abs(y[k:] - np.median(y[k:])))
                if loss < min_loss:
                    min_loss, best_k = loss, k

            if best_k is None:
                continue

            m1 = float(np.median(y[:best_k]))
            m2 = float(np.median(y[best_k:]))
            scale = float(np.exp(m2) / np.exp(m1))
            delta_log = m2 - m1

            diffs = np.diff(y)
            mad_diff = float(np.median(np.abs(diffs - np.median(diffs))))
            noise = max(1.4826 * mad_diff, 0.05)
            snr = abs(delta_log) / noise

            if snr >= 2.5 and (scale < 0.6 or scale > 1.6):
                coarse_ts = d_res.index[best_k]
                search_start = coarse_ts - pd.Timedelta(hours=12)
                search_end = coarse_ts + pd.Timedelta(hours=12)
                # Search for best split within +-12 h on the 10-minute log-ratio series
                sub_w_10m = log_r.loc[search_start:search_end].dropna()

                best_step_ts = coarse_ts
                if len(sub_w_10m) >= 20:
                    yw10 = sub_w_10m.values
                    min_w_loss, best_wk = float("inf"), None
                    for kw in range(5, len(yw10) - 5):
                        loss_w = np.sum(np.abs(yw10[:kw] - np.median(yw10[:kw]))) + np.sum(np.abs(yw10[kw:] - np.median(yw10[kw:])))
                        if loss_w < min_w_loss:
                            min_w_loss, best_wk = loss_w, kw
                    if best_wk is not None:
                        # start_utc = first reading after the split
                        best_step_ts = sub_w_10m.index[best_wk]

                df_s = pack.data[s]
                last_ts = df_s["timestamp_utc"].iloc[-1]
                start_ts_str = best_step_ts.strftime("%Y-%m-%d %H:%M")

                # Recompute exact scale factor from 10-minute series before vs after changepoint
                log_pre = float(np.median(log_r.loc[:best_step_ts].dropna()))
                log_post = float(np.median(log_r.loc[best_step_ts:].dropna()))
                scale_recomputed = float(np.exp(log_post) / np.exp(log_pre))
                mult_factor = 1.0 / scale_recomputed

                events.append(Event(
                    station_id=s,
                    channel="wind_kmh",
                    start_utc=start_ts_str,
                    end_utc=str(last_ts),
                    issue="scale change",
                    action="correct",
                    note=f"Persistent wind speed scale drop by factor of {scale_recomputed:.2f} relative to peers; multiply wind_kmh by {mult_factor:.2f} from {start_ts_str} to {last_ts}.",
                    check_name="scale_change"
                ))

    return events


# Robust MAD-based z >= 4 marks genuinely odd events (~0.006% Gaussian tail) while ignoring routine daily noise.
Z_ODD_THRESHOLD = 4.0


def _robust_scale(s: pd.Series, min_s: float = 0.1) -> float:
    """Compute robust dispersion using active (non-zero) MAD guarded by quantile spread."""
    s = s.dropna()
    if len(s) < 20:
        return min_s
    # Avoid zero-inflated MAD collapse on channels that are zero at night (e.g. ghi_wm2)
    if (s.abs() < 1e-6).mean() > 0.35:
        act = s[s.abs() >= 1e-6]
        if len(act) >= 20:
            s = act
    med = float(s.median())
    mad_s = 1.4826 * float((s - med).abs().median())
    upper_s = float(s.quantile(0.8413) - med)
    lower_s = float(med - s.quantile(0.1587))
    return max(mad_s, (upper_s + lower_s) / 2.0, upper_s * 0.85, min_s)


def check_peer_comparison(pack: DataPack) -> List[Event]:
    """Check 4: Rain peer comparison (daily totals and clog dump + undercount exclusion)."""
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    rain_series = {}
    for s in stations:
        df_s = pack.data.get(s)
        if df_s is not None and not df_s.empty and "rain_mm" in df_s.columns:
            rain_series[s] = df_s.drop_duplicates("ts").set_index("ts")["rain_mm"]
    if len(rain_series) >= 3:
        wide_rain = pd.DataFrame(rain_series)
        daily_rain = wide_rain.resample("1D").sum()

        for s in stations:
            if s not in wide_rain.columns:
                continue
            peers = [p for p in stations if p != s and p in wide_rain.columns]
            peer_daily = daily_rain[peers].median(axis=1)

            for dt in daily_rain.index:
                s_day = daily_rain.loc[dt, s]
                p_day = peer_daily.loc[dt]
                if s_day > 10.0 and p_day <= 1.0:
                    day_sub = wide_rain.loc[str(dt.date()), s]
                    dump_indices = day_sub[day_sub >= 5.0].index
                    if len(dump_indices) > 0:
                        end_ts = dump_indices[-1]
                        dump_total = float(day_sub.loc[dump_indices[0]:end_ts].sum())

                        curr_idx = list(daily_rain.index).index(dt)
                        start_day = dt
                        for k in range(curr_idx - 1, -1, -1):
                            prev_d = daily_rain.index[k]
                            if peer_daily.loc[prev_d] >= 0.5 and daily_rain.loc[prev_d, s] <= 0.1:
                                start_day = prev_d
                            else:
                                break

                        peer_10m = wide_rain.loc[str(start_day.date()):, peers].sum(axis=1)
                        rain_pts = peer_10m[peer_10m > 0]
                        start_ts = rain_pts.index[0] if not rain_pts.empty else dump_indices[0]

                        peer_totals = {p: float(wide_rain.loc[start_ts:end_ts, p].sum()) for p in peers}
                        p_med = float(np.median(list(peer_totals.values())))
                        p_min = float(np.min(list(peer_totals.values())))
                        p_max = float(np.max(list(peer_totals.values())))
                        top_peers = sorted(peer_totals.items(), key=lambda x: x[1], reverse=True)
                        p_str = ", ".join([f"{p}: {tot:.1f} mm" for p, tot in top_peers[:3]])

                        start_str = start_ts.strftime("%Y-%m-%d %H:%M")
                        end_str = end_ts.strftime("%Y-%m-%d %H:%M")

                        events.append(Event(
                            station_id=s,
                            channel="rain_mm",
                            start_utc=start_str,
                            end_utc=end_str,
                            issue="rain gauge clog and undercount",
                            action="exclude",
                            note=f"Rain gauge recorded 0.0 mm while peers recorded rain (median {p_med:.1f} mm, range {p_min:.1f} to {p_max:.1f} mm, top: {p_str}), followed by a {dump_total:.1f} mm trapped water dump; exclude clogged period.",
                            check_name="rain_clog_dump"
                        ))

    return events


def check_anomalies_with_peer_test(pack: DataPack, base_events: List[Event]) -> List[Event]:
    """Build daily-cycle-removed anomaly series masking base faulty intervals, run
    fast_3h / shift_24h / excursion_24h detectors on every channel except rain_mm,
    and classify via unified anomaly-correlation peer test (keep vs exclude).
    """
    events: List[Event] = []
    stations = sorted(list(pack.stations.index))
    if len(stations) < 3:
        return events

    channels = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "ghi_wm2"]
    anom_wide: Dict[str, pd.DataFrame] = {}
    raw_wide: Dict[str, pd.DataFrame] = {}

    # Mask every interval already flagged exclude or correct (except metadata & valid 1st duplicate copy)
    for ch in channels:
        anom_dict = {}
        raw_dict = {}
        for st in stations:
            df = pack.data.get(st)
            if df is None or df.empty or ch not in df.columns:
                continue
            ser = df.drop_duplicates("ts").set_index("ts")[ch].astype(float).sort_index()
            ser = ser.resample("10min").mean()

            for ev in base_events:
                if ev.station_id != st or ev.channel == "metadata" or ev.issue == "duplicate timestamps":
                    continue
                if ev.channel == ch or ev.channel == "all":
                    s_t = pd.to_datetime(ev.start_utc, errors="coerce")
                    e_t = pd.to_datetime(ev.end_utc, errors="coerce")
                    if pd.notna(s_t) and pd.notna(e_t):
                        ser.loc[s_t:e_t] = np.nan

            raw_dict[st] = ser
            # Remove daily cycle: value minus station's own median for same time of day
            tod_med = ser.groupby(ser.index.time).transform("median")
            anom_dict[st] = ser - tod_med

        if len(anom_dict) >= 3:
            raw_wide[ch] = pd.DataFrame(raw_dict)
            anom_wide[ch] = pd.DataFrame(anom_dict)

    det_labels = {
        "fast_3h": "rapid 3h anomaly change",
        "shift_24h": "24h mean shift",
        "excursion_24h": "multi-day 24h mean excursion",
    }

    for ch, df_a in anom_wide.items():
        # Pick peers by correlation of anomaly series (not raw values)
        corr_a = df_a.corr(min_periods=100)

        sig_fast = df_a - df_a.shift(18)
        pre24 = df_a.rolling("24h", min_periods=120).mean()
        post24 = df_a[::-1].rolling("24h", min_periods=120).mean()[::-1]
        sig_shift = post24 - pre24
        sig_exc = pre24

        chan_candidates = []
        for det_name, sig_df in [("fast_3h", sig_fast), ("shift_24h", sig_shift), ("excursion_24h", sig_exc)]:
            sig_stats = {}
            for st in df_a.columns:
                s = sig_df[st].dropna()
                sc = _robust_scale(s)
                if ch == "ghi_wm2" and det_name == "fast_3h":
                    day_sc = _robust_scale(df_a[st].where(raw_wide[ch][st] > 50).dropna())
                    sc = max(sc, day_sc)
                sig_stats[st] = (float(s.median()) if not s.empty else 0.0, sc)

            for st in stations:
                if st not in sig_df.columns:
                    continue
                s = sig_df[st].dropna()
                if s.empty:
                    continue
                med, sc = sig_stats[st]
                z = (s - med) / sc
                hits = z[z.abs() >= Z_ODD_THRESHOLD]
                if hits.empty:
                    continue

                ordered = hits.abs().sort_values(ascending=False)
                sel: List[pd.Timestamp] = []
                for ts, _ in ordered.items():
                    if all(abs(ts - x) >= pd.Timedelta(hours=12) for x in sel):
                        sel.append(ts)

                for ts in sel:
                    zval = float(z.loc[ts])
                    val = float(s.loc[ts])
                    sign = 1.0 if zval > 0 else -1.0

                    if det_name == "fast_3h":
                        s_t, e_t = ts - pd.Timedelta(hours=3), ts
                    elif det_name == "shift_24h":
                        s_t, e_t = ts - pd.Timedelta(hours=12), ts + pd.Timedelta(hours=12)
                    else:
                        same = z[(sign * z) >= 2.0]
                        grp = (same.index.to_series().diff() > pd.Timedelta(hours=2)).cumsum()
                        blk = same.index[grp == grp.loc[ts]]
                        s_t, e_t = blk[0], blk[-1]

                    # Peer test within +-6h on unmasked peers ranked by anomaly correlation
                    peers = corr_a[st].drop(st).dropna().sort_values(ascending=False).index.tolist()
                    avail_peers = []
                    matched_peers = []
                    for p in peers:
                        pw = sig_df[p].loc[ts - pd.Timedelta(hours=6):ts + pd.Timedelta(hours=6)].dropna()
                        if pw.empty:
                            continue
                        avail_peers.append(p)
                        pmed, psc = sig_stats[p]
                        pz_win = (pw - pmed) / psc
                        p_idx = pz_win.idxmax() if sign > 0 else pz_win.idxmin()
                        p_ext = float(pz_win.loc[p_idx])
                        if sign * p_ext >= 1.0:
                            matched_peers.append((p, float(pw.loc[p_idx])))

                    corrob = len(avail_peers) >= 2 and len(matched_peers) >= len(avail_peers) / 2.0
                    chan_candidates.append({
                        "st": st,
                        "det": det_name,
                        "s_t": s_t,
                        "e_t": e_t,
                        "val": val,
                        "z": zval,
                        "corrob": corrob,
                        "matched": matched_peers,
                        "n_avail": len(avail_peers),
                    })

        # Merge overlapping or nearby (<= 12h) candidates per station in this channel
        by_st: Dict[str, List[dict]] = {}
        for c in chan_candidates:
            by_st.setdefault(c["st"], []).append(c)

        for st, lst in by_st.items():
            # Split by outcome so keep and exclude never merge across actions
            for outcome_flag in (True, False):
                sub = [x for x in lst if x["corrob"] is outcome_flag]
                if not sub:
                    continue
                sub.sort(key=lambda x: x["s_t"])
                merged = [sub[0]]
                for nxt in sub[1:]:
                    if nxt["s_t"] <= merged[-1]["e_t"] + pd.Timedelta(hours=12):
                        merged[-1]["e_t"] = max(merged[-1]["e_t"], nxt["e_t"])
                        if abs(nxt["z"]) > abs(merged[-1]["z"]):
                            merged[-1]["det"] = nxt["det"]
                            merged[-1]["val"] = nxt["val"]
                            merged[-1]["z"] = nxt["z"]
                            merged[-1]["matched"] = nxt["matched"]
                            merged[-1]["n_avail"] = nxt["n_avail"]
                    else:
                        merged.append(nxt)

                for m in merged:
                    s_str = m["s_t"].strftime("%Y-%m-%d %H:%M")
                    e_str = m["e_t"].strftime("%Y-%m-%d %H:%M")
                    desc = det_labels[m["det"]]
                    if m["corrob"]:
                        peer_str = ", ".join(f"{p}: {pv:+.2f}" for p, pv in m["matched"])
                        note = (
                            f"{ch} {desc} of {m['val']:+.2f} (z={m['z']:+.1f}) matches "
                            f"{len(m['matched'])} of {m['n_avail']} unmasked peers ({peer_str})."
                        )
                        events.append(Event(
                            station_id=st,
                            channel=ch,
                            start_utc=s_str,
                            end_utc=e_str,
                            issue=f"real {desc}",
                            action="keep",
                            note=note,
                            check_name=f"anomaly_{m['det']}"
                        ))
                    else:
                        note = (
                            f"{ch} {desc} of {m['val']:+.2f} (z={m['z']:+.1f}) is uncorroborated "
                            f"({len(m['matched'])} of {m['n_avail']} unmasked peers match); exclude anomalous interval."
                        )
                        events.append(Event(
                            station_id=st,
                            channel=ch,
                            start_utc=s_str,
                            end_utc=e_str,
                            issue=f"uncorroborated {desc}",
                            action="exclude",
                            note=note,
                            check_name=f"anomaly_{m['det']}_uncorrob"
                        ))

    return events


def check_gps(pack: DataPack) -> List[Event]:
    """Check 6: GPS.
    Parse RMC/GGA, skip no-fix rows; compare GPS time with logger time (clock offset)
    and median GPS position with stations.csv (> 1 km = metadata flag).
    """
    events: List[Event] = []

    for st_id in pack.stations.index:
        gps_df = pack.gps.get(st_id)
        if gps_df is None or gps_df.empty:
            continue

        valid = gps_df[gps_df["status"] == "A"]
        if valid.empty:
            continue

        # 1. Median position check vs stations.csv (> 1 km = metadata flag)
        valid_coords = valid.dropna(subset=["lat", "lon"])
        if len(valid_coords) >= 5:
            med_lat = float(np.median(valid_coords["lat"]))
            med_lon = float(np.median(valid_coords["lon"]))
            std_lat = float(np.std(valid_coords["lat"]))
            std_lon = float(np.std(valid_coords["lon"]))

            meta_lat = float(pack.stations.loc[st_id, "lat"])
            meta_lon = float(pack.stations.loc[st_id, "lon"])

            dlat_km = (med_lat - meta_lat) * 111.0
            dlon_km = (med_lon - meta_lon) * 111.0 * np.cos(np.radians(meta_lat))
            dist_km = float(np.hypot(dlat_km, dlon_km))

            # If GPS position is stable (small spread < 0.05 deg) but differs from stations.csv (> 1 km)
            if dist_km > 1.0 and std_lat < 0.05 and std_lon < 0.05:
                df_s = pack.data.get(st_id)
                start_ts = df_s["timestamp_utc"].iloc[0] if df_s is not None and not df_s.empty else "start"
                end_ts = df_s["timestamp_utc"].iloc[-1] if df_s is not None and not df_s.empty else "end"

                events.append(Event(
                    station_id=st_id,
                    channel="metadata",
                    start_utc=str(start_ts),
                    end_utc=str(end_ts),
                    issue="incorrect station coordinates",
                    action="correct",
                    note=f"Median GPS coordinates ({med_lat:.4f}, {med_lon:.4f}) differ from stations.csv ({meta_lat:.4f}, {meta_lon:.4f}) by {dist_km:.2f} km; update stations.csv coordinates to lat={med_lat:.4f}, lon={med_lon:.4f}.",
                    check_name="gps_metadata_coords"
                ))

        # 2. Clock offset check
        valid_offsets = valid.dropna(subset=["offset_sec"])
        if not valid_offsets.empty:
            bad_offsets = valid_offsets[valid_offsets["offset_sec"].abs() >= 120.0]
            if len(bad_offsets) >= 5:
                med_offset_sec = float(bad_offsets["offset_sec"].median())
                med_offset_min = med_offset_sec / 60.0
                round_hours = round(med_offset_sec / 3600.0)

                first_bad_gps_log = bad_offsets["logger_ts"].iloc[0]
                df_s = pack.data.get(st_id)
                if df_s is not None and not df_s.empty:
                    d = df_s["ts"].diff()
                    back_jumps = df_s[d < pd.Timedelta(0)]
                    if not back_jumps.empty:
                        start_ts = back_jumps["timestamp_utc"].iloc[0]
                    else:
                        start_ts = df_s.loc[df_s["ts"] >= first_bad_gps_log, "timestamp_utc"].iloc[0]
                    end_ts = df_s["timestamp_utc"].iloc[-1]

                    shift_fix_hours = -round_hours
                    events.append(Event(
                        station_id=st_id,
                        channel="all",
                        start_utc=str(start_ts),
                        end_utc=str(end_ts),
                        issue="clock offset",
                        action="correct",
                        note=f"Logger clock offset by {med_offset_min:.1f} min ({med_offset_min/60.0:+.1f} h) relative to GPS; correct by adding {shift_fix_hours} hours to timestamps from {start_ts} to {end_ts}.",
                        check_name="gps_clock_offset"
                    ))

    return events


def check_solar_noon(pack: DataPack) -> List[Event]:
    """Check 7: Solar noon.
    Daily sunlight peak vs expected solar noon from longitude; backup clock check when GPS is missing.
    """
    events: List[Event] = []

    for st_id in pack.stations.index:
        gps_df = pack.gps.get(st_id)
        has_gps_clock = False
        if gps_df is not None and not gps_df.empty:
            valid_gps = gps_df[gps_df["status"] == "A"]
            if (valid_gps["offset_sec"].abs() >= 120.0).sum() >= 5:
                has_gps_clock = True

        df_s = pack.data.get(st_id)
        if df_s is None or df_s.empty or "ghi_wm2" not in df_s.columns:
            continue

        df_clean = df_s.drop_duplicates("ts").set_index("ts")
        lon = float(pack.stations.loc[st_id, "lon"])
        exp_noon_utc = 12.0 - lon / 15.0

        daily_peaks = df_clean["ghi_wm2"].groupby(df_clean.index.date).idxmax()
        peak_hours = daily_peaks.map(lambda t: t.hour + t.minute / 60.0)
        offsets = peak_hours - exp_noon_utc

        if not has_gps_clock:
            bad_days = offsets[offsets.abs() >= 2.0]
            if len(bad_days) >= 7:
                med_shift = float(bad_days.median())
                shift_hours = round(med_shift)
                start_date = bad_days.index[0].strftime("%Y-%m-%d")
                end_date = bad_days.index[-1].strftime("%Y-%m-%d")

                events.append(Event(
                    station_id=st_id,
                    channel="all",
                    start_utc=f"{start_date} 00:00",
                    end_utc=f"{end_date} 23:50",
                    issue="clock offset",
                    action="correct",
                    note=f"Solar noon peak is shifted by {med_shift:.1f} h from expected noon {exp_noon_utc:.2f} UTC; correct by adding {-shift_hours} hours to timestamps from {start_date} to {end_date}.",
                    check_name="solar_noon_clock"
                ))

    return events


def check_maintenance_log(pack: DataPack, events: List[Event]) -> List[Event]:
    """Check 8: Maintenance log.
    Attach a note only if it is the same station and its date is within the flag window +-1 day.
    Never attach to metadata or whole-period flags.
    Never attach notes that say nothing to report (routine, all good).
    NEVER create a flag from a note alone.
    """
    if not pack.maintenance:
        return events

    channel_keywords = {
        "pressure": ["pressure_hpa"],
        "board": ["pressure_hpa"],
        "humidity": ["rh_pct"],
        "anemometer": ["wind_kmh"],
        "cups": ["wind_kmh"],
        "rain": ["rain_mm"],
        "funnel": ["rain_mm"],
        "clock": ["all"],
        "battery": ["all"],
        "reboot": ["all"],
        "sim": ["all"],
        "website": ["all"],
        "twice": ["all"],
    }

    skip_phrases = [
        "nothing to report",
        "all good",
        "routine check",
        "routine inspection",
        "snowed in",
        "repainted",
        "painted the fence",
    ]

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
            ev_dur = (ev_end - ev_start).total_seconds()
            if total_dur > 0 and ev_dur >= 0.8 * total_dur:
                continue

        win_start = (ev_start - pd.Timedelta(days=1)).date()
        win_end = (ev_end + pd.Timedelta(days=1)).date()

        matched_texts = []
        for m in pack.maintenance:
            if m.station_id == ev.station_id:
                text_lower = m.text.lower()
                if any(sp in text_lower for sp in skip_phrases):
                    continue

                m_date = pd.to_datetime(m.date).date()
                if win_start <= m_date <= win_end:
                    relevant = False
                    for kw, chans in channel_keywords.items():
                        if kw in text_lower and ev.channel in chans:
                            relevant = True
                            break
                    if relevant:
                        clean_text = m.text.replace('"', "'").rstrip(".")
                        matched_texts.append(f"(maintenance log on {m.date}: '{clean_text}')")

        if matched_texts:
            joined_maint = "; ".join(matched_texts)
            base_note = ev.note.rstrip(".")
            ev.note = f"{base_note} {joined_maint}."

    return events


# ==============================================================================
# DECIDE
# ==============================================================================

def decide_flags(pack: DataPack, events: List[Event]) -> List[Event]:
    """Apply decision rules to consolidate and classify check events."""
    if not events:
        return []

    by_st_ch: Dict[Tuple[str, str], List[Event]] = {}
    for ev in events:
        by_st_ch.setdefault((ev.station_id, ev.channel), []).append(ev)

    consolidated: List[Event] = []

    for (st_id, ch), group in by_st_ch.items():
        clock_events = [e for e in group if e.issue == "clock offset" and e.action == "correct"]
        if clock_events:
            clk_ev = clock_events[0]
            keep_in_all = [clk_ev]
            for e in group:
                if e.issue == "data gap":
                    keep_in_all.append(e)
                elif e.issue == "duplicate timestamps" and e.action == "correct":
                    keep_in_all.append(e)
            group = keep_in_all

        group.sort(key=lambda x: str(x.start_utc))

        merged_group: List[Event] = []
        curr = group[0]

        for nxt in group[1:]:
            c_end = pd.to_datetime(curr.end_utc, errors="coerce")
            n_start = pd.to_datetime(nxt.start_utc, errors="coerce")
            n_end = pd.to_datetime(nxt.end_utc, errors="coerce")

            gap_limit = pd.Timedelta(hours=12) if curr.action == "keep" else pd.Timedelta(hours=2)
            if pd.notna(c_end) and pd.notna(n_start) and n_start <= c_end + gap_limit and curr.action == nxt.action:
                new_end = max(c_end, n_end).strftime("%Y-%m-%d %H:%M")
                curr.end_utc = new_end
                if curr.issue != nxt.issue:
                    if "physical limit" in curr.issue or "stuck" in curr.issue:
                        curr.issue = "sensor failure"
                if len(nxt.note) > len(curr.note):
                    curr.note = nxt.note
            else:
                merged_group.append(curr)
                curr = nxt
        merged_group.append(curr)

        consolidated.extend(merged_group)

    final_flags: List[Event] = []
    for ev in consolidated:
        cleaned_note = " ".join(ev.note.split()).strip()
        if not cleaned_note.endswith("."):
            cleaned_note += "."
        ev.note = cleaned_note

        final_flags.append(ev)

    final_flags.sort(key=lambda x: (x.station_id, x.start_utc, x.channel))
    return final_flags


# ==============================================================================
# WRITE
# ==============================================================================

def format_utc(dt_val) -> str:
    """Ensure timestamp is strictly formatted as YYYY-MM-DD HH:MM."""
    ts = pd.to_datetime(dt_val, errors="coerce")
    if pd.isna(ts):
        return str(dt_val)
    return ts.strftime("%Y-%m-%d %H:%M")


def write_flags(flags: List[Event], output_path: str = "flags.csv") -> None:
    """Write flags list to CSV with exact required columns."""
    rows = []
    for ev in flags:
        rows.append({
            "station_id": ev.station_id,
            "channel": ev.channel,
            "start_utc": format_utc(ev.start_utc),
            "end_utc": format_utc(ev.end_utc),
            "issue": ev.issue,
            "action": ev.action,
            "note": ev.note,
        })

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

def _diag_robust_sigma(s: pd.Series) -> float:
    """Compute robust standard deviation estimate from MAD without hardcoded thresholds."""
    s_clean = s.dropna()
    if len(s_clean) < 10:
        return 1e-6
    med = float(s_clean.median())
    dev = (s_clean - med).abs()
    mad = float(dev.median())
    if mad == 0.0:
        nz = dev[dev > 0]
        mad = float(nz.median()) if not nz.empty else float(s_clean.std())
    return max(1.4826 * mad, 1e-6)


def _decluster_top_k(z_series: pd.Series, k: int = 10, min_gap_hours: int = 24) -> List[pd.Timestamp]:
    """Return top k peak timestamps separated by at least min_gap_hours."""
    ordered = z_series.dropna().abs().sort_values(ascending=False)
    selected: List[pd.Timestamp] = []
    min_gap = pd.Timedelta(hours=min_gap_hours)
    for ts, _ in ordered.items():
        if all(abs(ts - prev) >= min_gap for prev in selected):
            selected.append(ts)
            if len(selected) >= k:
                break
    return selected


def diagnose_pack(pack: DataPack) -> None:
    """Print top 10 candidate events before peer test for every channel, station, and detector."""
    stations = sorted(list(pack.stations.index))
    channels = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "rain_mm", "ghi_wm2"]

    print(f"{'station':<8} {'channel':<13} {'detector':<14} {'start_utc':<17} {'size_units':>11} {'robust_z':>9} {'peers_+-6h':>11}")
    print("-" * 89)

    for ch in channels:
        s_dict = {}
        for st in stations:
            df = pack.data.get(st)
            if df is None or df.empty or ch not in df.columns:
                continue
            ser = df.drop_duplicates("ts").set_index("ts")[ch].astype(float).sort_index()
            ser = ser.resample("10min").mean()
            s_dict[st] = ser
        if not s_dict:
            continue
        df_ch = pd.DataFrame(s_dict)

        # Compute raw signals for all stations on this channel
        # (a) fast 3h change
        if ch == "rain_mm":
            sig_a = df_ch.rolling("3h", min_periods=6).sum()
        else:
            sig_a = df_ch - df_ch.shift(18)

        # (b) 24h mean change (post 24h mean minus pre 24h mean)
        pre_24 = df_ch.rolling("24h", min_periods=120).mean()
        post_24 = df_ch[::-1].rolling("24h", min_periods=120).mean()[::-1]
        sig_b = post_24 - pre_24

        # (c) 24h mean excursion from station median
        m24 = pre_24
        med_c = m24.median()
        sig_c = m24 - med_c

        detectors = [
            ("fast_3h", sig_a, pd.Timedelta(hours=3)),
            ("shift_24h", sig_b, pd.Timedelta(0)),
            ("excursion_24h", sig_c, pd.Timedelta(0)),
        ]

        for det_name, sig_df, start_offset in detectors:
            # Compute station-level robust z series
            z_df = pd.DataFrame(index=sig_df.index, columns=sig_df.columns, dtype=float)
            for st in sig_df.columns:
                s = sig_df[st]
                med = float(s.dropna().median()) if not s.dropna().empty else 0.0
                scale = _diag_robust_sigma(s)
                z_df[st] = (s - med) / scale

            for st in stations:
                if st not in sig_df.columns:
                    continue
                peaks = _decluster_top_k(z_df[st], k=10, min_gap_hours=24)
                other_stations = [p for p in stations if p != st and p in z_df.columns]
                n_peers = len(other_stations)

                for ts in peaks:
                    unit_val = float(sig_df.loc[ts, st])
                    z_val = float(z_df.loc[ts, st])
                    sign = 1.0 if z_val >= 0 else -1.0
                    w_start = ts - pd.Timedelta(hours=6)
                    w_end = ts + pd.Timedelta(hours=6)

                    k_match = 0
                    for p in other_stations:
                        pw = z_df.loc[w_start:w_end, p].dropna()
                        if pw.empty:
                            continue
                        p_ext = float(pw.max() if sign > 0 else pw.min())
                        if sign * p_ext >= 1.5:
                            k_match += 1

                    start_str = (ts - start_offset).strftime("%Y-%m-%d %H:%M")
                    print(
                        f"{st:<8} {ch:<13} {det_name:<14} {start_str:<17} "
                        f"{unit_val:>+11.2f} {z_val:>+9.2f} {f'{k_match} of {n_peers}':>11}"
                    )


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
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

    # Run anomaly-series detectors masking base faulty intervals, with unified peer test
    anom_events = check_anomalies_with_peer_test(pack, raw_events)
    raw_events.extend(anom_events)

    events_with_maint = check_maintenance_log(pack, raw_events)
    final_flags = decide_flags(pack, events_with_maint)
    write_flags(final_flags, "flags.csv")


if __name__ == "__main__":
    main()
