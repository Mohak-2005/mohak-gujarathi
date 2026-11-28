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
        # Identify the duplicate copies (keep='first' selects subsequent occurrences)
        dup_copy_mask = df.duplicated(subset=["timestamp_utc"], keep="first")
        if dup_copy_mask.any():
            dup_indices = df.index[dup_copy_mask].tolist()
            # Group into contiguous blocks in index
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

                # Check if all duplicate rows in this block match the original row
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
        # A backwards jump occurs where ts[i] < ts[i-1]
        ts_series = df["ts"]
        d = ts_series.diff()
        backwards_indices = df.index[d < pd.Timedelta(0)].tolist()
        for idx in backwards_indices:
            # Check if this index is already inside an identical duplicate block that will be dropped
            # If so, dropping the duplicate block resolves the backwards jump.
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
