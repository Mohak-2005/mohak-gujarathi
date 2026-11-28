"""Core verification checks for weather-station data packs."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from checker.load import DataPack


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
    # Terrestrial air temperature bounds in °C; outside this range denotes sensor failure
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
    # In 10 minutes, air temperature cannot physically jump by 20 °C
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
                    # Group into contiguous intervals
                    intervals = []
                    curr_start = bad_indices[0]
                    curr_end = bad_indices[0]
                    for idx in bad_indices[1:]:
                        if idx == curr_end + 1:
                            curr_end = idx
                        else:
                            intervals.append((curr_start, curr_end))
                            curr_start = idx
                            curr_end = idx
                    intervals.append((curr_start, curr_end))

                    for s_idx, e_idx in intervals:
                        cnt = e_idx - s_idx + 1
                        v_min = float(np.nanmin(vals[s_idx:e_idx + 1]))
                        v_max = float(np.nanmax(vals[s_idx:e_idx + 1]))
                        start_ts = df.iloc[s_idx]["timestamp_utc"]
                        end_ts = df.iloc[e_idx]["timestamp_utc"]
                        for i in range(s_idx, e_idx + 1):
                            flagged_indices.add(i)

                        events.append(Event(
                            station_id=st_id,
                            channel=col,
                            start_utc=str(start_ts),
                            end_utc=str(end_ts),
                            issue="physical limit exceeded",
                            action="exclude",
                            note=f"{cnt} readings outside physical limits [{low:.0f}, {high:.0f}] (min {v_min:.1f}, max {v_max:.1f}); exclude invalid sensor readings.",
                            check_name="physical_limit"
                        ))

            # 2. Isolated error-code spikes
            if col in SPIKE_MIN_DIFF:
                min_diff = SPIKE_MIN_DIFF[col]
                for i in range(3, n - 3):
                    if i in flagged_indices:
                        continue
                    # Surrounding 6 neighbors (3 before, 3 after)
                    surr = np.concatenate([vals[i - 3:i], vals[i + 1:i + 4]])
                    if np.isnan(surr).any() or np.isnan(vals[i]):
                        continue
                    med = float(np.median(surr))
                    mad = float(np.median(np.abs(surr - med)))
                    sigma = max(1.4826 * mad, 0.1)
                    diff = abs(vals[i] - med)

                    # An isolated spike must exceed the physical jump threshold and be > 10 * sigma
                    if diff >= min_diff and diff > 10.0 * sigma:
                        # Immediate neighbors must be consistent with the local median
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
            # Ignore rain_mm completely as per prompt
            if col == "rain_mm" or col not in df.columns:
                continue

            vals = df[col]
            # Ignore zero runs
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
