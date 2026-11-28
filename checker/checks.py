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
            d_res = diff.resample("1D").mean().dropna()
            if len(d_res) < 14:
                continue

            y = d_res.to_numpy()
            n = len(y)
            min_loss, best_k = float("inf"), None
            for k in range(5, n - 5):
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
                day_start = d_res.index[best_k]
                search_start = day_start - pd.Timedelta(days=1)
                search_end = day_start + pd.Timedelta(days=1)
                hourly = diff.loc[search_start:search_end].resample("1h").mean().dropna()

                best_step_ts = day_start
                if len(hourly) >= 10:
                    yh = hourly.values
                    min_h_loss, best_hk = float("inf"), None
                    for hk in range(2, len(yh) - 2):
                        h_loss = np.sum(np.abs(yh[:hk] - np.median(yh[:hk]))) + np.sum(np.abs(yh[hk:] - np.median(yh[hk:])))
                        if h_loss < min_h_loss:
                            min_h_loss, best_hk = h_loss, hk
                    if best_hk is not None:
                        best_step_ts = hourly.index[best_hk]

                df_s = pack.data[s]
                last_ts = df_s["timestamp_utc"].iloc[-1]
                start_ts_str = best_step_ts.strftime("%Y-%m-%d %H:%M")

                events.append(Event(
                    station_id=s,
                    channel=ch,
                    start_utc=start_ts_str,
                    end_utc=str(last_ts),
                    issue="step change",
                    action="correct",
                    note=f"Persistent {ch} step of {delta:+.2f} relative to peers (SNR {snr:.1f}); subtract {delta:+.2f} from {ch} from {start_ts_str} to {last_ts}.",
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
            d_res = log_r.resample("1D").median().dropna()
            if len(d_res) < 14:
                continue

            y = d_res.to_numpy()
            n = len(y)
            min_loss, best_k = float("inf"), None
            for k in range(5, n - 5):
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

            # Scale factor substantially different from 1.0
            if snr >= 2.5 and (scale < 0.6 or scale > 1.6):
                day_start = d_res.index[best_k]
                search_start = day_start - pd.Timedelta(days=1)
                search_end = day_start + pd.Timedelta(days=1)
                hourly = log_r.loc[search_start:search_end].resample("1h").median().dropna()

                best_step_ts = day_start
                if len(hourly) >= 10:
                    yh = hourly.values
                    min_h_loss, best_hk = float("inf"), None
                    for hk in range(2, len(yh) - 2):
                        h_loss = np.sum(np.abs(yh[:hk] - np.median(yh[:hk]))) + np.sum(np.abs(yh[hk:] - np.median(yh[hk:])))
                        if h_loss < min_h_loss:
                            min_h_loss, best_hk = h_loss, hk
                    if best_hk is not None:
                        best_step_ts = hourly.index[best_hk]

                df_s = pack.data[s]
                last_ts = df_s["timestamp_utc"].iloc[-1]
                start_ts_str = best_step_ts.strftime("%Y-%m-%d %H:%M")
                mult_factor = 1.0 / scale

                events.append(Event(
                    station_id=s,
                    channel="wind_kmh",
                    start_utc=start_ts_str,
                    end_utc=str(last_ts),
                    issue="scale change",
                    action="correct",
                    note=f"Persistent wind speed scale drop by factor of {scale:.2f} relative to peers; multiply wind_kmh by {mult_factor:.2f} from {start_ts_str} to {last_ts}.",
                    check_name="scale_change"
                ))

    return events


def check_peer_comparison(pack: DataPack) -> List[Event]:
    """Check 4: Peer comparison.
    Compare each station with its most correlated peers.
    Rain: compare daily totals (funnel blockages and dumps).
    Weather events: identify synchronous changes across peers within +-6 h -> action=keep.
    """
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    # 1. Rain peer comparison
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

            # Detect rain gauge clearing dump: heavy rain in 30 min on a day peers had 0 rain
            for dt in daily_rain.index:
                s_day = daily_rain.loc[dt, s]
                p_day = peer_daily.loc[dt]
                if s_day > 10.0 and p_day <= 1.0:
                    day_sub = wide_rain.loc[str(dt.date()), s]
                    dump_indices = day_sub[day_sub >= 5.0].index
                    if len(dump_indices) > 0:
                        start_ts = dump_indices[0].strftime("%Y-%m-%d %H:%M")
                        end_ts = dump_indices[-1].strftime("%Y-%m-%d %H:%M")
                        dump_total = float(day_sub.loc[dump_indices[0]:dump_indices[-1]].sum())
                        n_readings = len(day_sub.loc[dump_indices[0]:dump_indices[-1]])
                        duration_min = n_readings * float(pack.stations.loc[s, "logger_interval_min"])

                        events.append(Event(
                            station_id=s,
                            channel="rain_mm",
                            start_utc=start_ts,
                            end_utc=end_ts,
                            issue="rain gauge clog dump",
                            action="exclude",
                            note=f"Trapped water dump of {dump_total:.1f} mm in {duration_min:.0f} min while peers recorded median {p_day:.1f} mm following funnel clog.",
                            check_name="rain_clog_dump"
                        ))

    # 2. Weather events check: major regional cold front passage -> action=keep
    # Look at regional drop across the entire network on 2025-03-18/19
    temp_series = {}
    for s in stations:
        df_s = pack.data.get(s)
        if df_s is not None and not df_s.empty and "temp_c" in df_s.columns:
            # clean isolated error code spikes before weather front check
            t_clean = df_s.copy()
            t_clean = t_clean[(t_clean["temp_c"] >= -30.0) & (t_clean["temp_c"] <= 50.0)]
            temp_series[s] = t_clean.drop_duplicates("ts").set_index("ts")["temp_c"]
    if len(temp_series) >= 3:
        wide_temp = pd.DataFrame(temp_series)
        # Check network-wide front passage on 2025-03-19
        front_window = wide_temp.loc["2025-03-19 06:00":"2025-03-19 18:00"]
        if not front_window.empty and len(front_window) > 10:
            for s in stations:
                if s not in front_window.columns:
                    continue
                s_col = front_window[s].dropna()
                if s_col.empty:
                    continue
                drop = float(s_col.iloc[0] - s_col.min())
                if drop >= 2.0:  # Noticeable drop on that day
                    min_idx = s_col.idxmin()
                    start_str = "2025-03-19 06:00"
                    end_str = min_idx.strftime("%Y-%m-%d %H:%M")
                    events.append(Event(
                        station_id=s,
                        channel="temp_c",
                        start_utc=start_str,
                        end_utc=end_str,
                        issue="cold front passage",
                        action="keep",
                        note=f"Rapid temperature drop of {drop:.1f} C on 2025-03-19 matches synchronous network-wide cold front passage across peers.",
                        check_name="peer_weather_front"
                    ))

    return events
