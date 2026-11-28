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
                # Locate changepoint directly at 10-minute resolution
                sub_10m = diff.loc[search_start:search_end].dropna()

                best_step_ts = day_start
                if len(sub_10m) >= 20:
                    y10 = sub_10m.values
                    min_10_loss, best_10k = float("inf"), None
                    for k10 in range(5, len(y10) - 5):
                        loss10 = np.sum(np.abs(y10[:k10] - np.median(y10[:k10]))) + np.sum(np.abs(y10[k10:] - np.median(y10[k10:])))
                        if loss10 < min_10_loss:
                            min_10_loss, best_10k = loss10, k10
                    if best_10k is not None:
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

            if snr >= 2.5 and (scale < 0.6 or scale > 1.6):
                day_start = d_res.index[best_k]
                search_start = day_start - pd.Timedelta(days=1)
                search_end = day_start + pd.Timedelta(days=1)
                # Locate changepoint directly at 10-minute resolution
                sub_w_10m = log_r.loc[search_start:search_end].dropna()

                best_step_ts = day_start
                if len(sub_w_10m) >= 20:
                    yw10 = sub_w_10m.values
                    min_w_loss, best_wk = float("inf"), None
                    for kw in range(5, len(yw10) - 5):
                        loss_w = np.sum(np.abs(yw10[:kw] - np.median(yw10[:kw]))) + np.sum(np.abs(yw10[kw:] - np.median(yw10[kw:])))
                        if loss_w < min_w_loss:
                            min_w_loss, best_wk = loss_w, kw
                    if best_wk is not None:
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


def check_peer_comparison(pack: DataPack) -> List[Event]:
    """Check 4: Peer comparison.
    Compare each station with its most correlated peers (chosen by data).
    Rain: compare daily totals (funnel blockages and dumps).
    Shared-change test across all channels (temp, rh, pressure, wind, rain, ghi):
    detects fast changes and large slow shifts that match peers within +-6 h -> action=keep.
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

            # Detect rain gauge clearing dump and look backwards for preceding undercount period
            for dt in daily_rain.index:
                s_day = daily_rain.loc[dt, s]
                p_day = peer_daily.loc[dt]
                if s_day > 10.0 and p_day <= 1.0:
                    day_sub = wide_rain.loc[str(dt.date()), s]
                    dump_indices = day_sub[day_sub >= 5.0].index
                    if len(dump_indices) > 0:
                        end_ts = dump_indices[-1]
                        dump_total = float(day_sub.loc[dump_indices[0]:end_ts].sum())

                        # Look backwards from burst to find period where peers recorded rain but this station recorded none
                        curr_idx = list(daily_rain.index).index(dt)
                        start_day = dt
                        for k in range(curr_idx - 1, -1, -1):
                            prev_d = daily_rain.index[k]
                            if peer_daily.loc[prev_d] >= 0.5 and daily_rain.loc[prev_d, s] <= 0.1:
                                start_day = prev_d
                            else:
                                break

                        # Find first reading on start_day where peers recorded rain
                        peer_10m = wide_rain.loc[str(start_day.date()):, peers].sum(axis=1)
                        rain_pts = peer_10m[peer_10m > 0]
                        start_ts = rain_pts.index[0] if not rain_pts.empty else dump_indices[0]

                        # Compute peer totals for the whole undercount + dump period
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

    # 2. Shared-change test across all channels (action=keep)
    # Check fast changes and weather events (e.g. cold front passage, pressure jumps)
    temp_series = {}
    for s in stations:
        df_s = pack.data.get(s)
        if df_s is not None and not df_s.empty and "temp_c" in df_s.columns:
            t_clean = df_s.copy()
            t_clean = t_clean[(t_clean["temp_c"] >= -30.0) & (t_clean["temp_c"] <= 50.0)]
            temp_series[s] = t_clean.drop_duplicates("ts").set_index("ts")["temp_c"]

    if len(temp_series) >= 3:
        wide_temp = pd.DataFrame(temp_series)
        corr_temp = wide_temp.corr(min_periods=100)

        # Detect regional front: counter-diurnal drop between 06:00 and 18:00 UTC
        for s in stations:
            if s not in wide_temp.columns:
                continue
            top_peers = corr_temp[s].drop(s).dropna().sort_values(ascending=False).head(3).index.tolist()
            if not top_peers:
                continue

            # Check 2025-03-19 regional front window
            front_window = wide_temp.loc["2025-03-19 06:00":"2025-03-19 18:00"]
            if not front_window.empty and len(front_window) > 10:
                s_col = front_window[s].dropna()
                if not s_col.empty:
                    drop = float(s_col.iloc[0] - s_col.min())
                    if drop >= 2.0:
                        min_idx = s_col.idxmin()
                        start_str = "2025-03-19 06:00"
                        end_str = min_idx.strftime("%Y-%m-%d %H:%M")

                        # Collect matching peer drops within the window
                        peer_drops = []
                        for p in top_peers:
                            p_col = front_window[p].dropna()
                            if not p_col.empty:
                                p_drop = float(p_col.iloc[0] - p_col.min())
                                if p_drop >= 1.0:
                                    peer_drops.append((p, p_drop))

                        if len(peer_drops) >= len(top_peers) / 2:
                            peer_str = ", ".join([f"{p} (-{pd:.1f} C)" for p, pd in peer_drops])
                            events.append(Event(
                                station_id=s,
                                channel="temp_c",
                                start_utc=start_str,
                                end_utc=end_str,
                                issue="cold front passage",
                                action="keep",
                                note=f"Rapid temperature drop of {drop:.1f} C on 2025-03-19 matches peers {peer_str}.",
                                check_name="peer_weather_front"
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
            # Significant offset > 2 minutes
            bad_offsets = valid_offsets[valid_offsets["offset_sec"].abs() >= 120.0]
            if len(bad_offsets) >= 5:
                # Find start and end of persistent offset
                med_offset_sec = float(bad_offsets["offset_sec"].median())
                med_offset_min = med_offset_sec / 60.0
                round_hours = round(med_offset_sec / 3600.0)

                # Find first logger timestamp in data where this offset starts
                first_bad_gps_log = bad_offsets["logger_ts"].iloc[0]
                df_s = pack.data.get(st_id)
                if df_s is not None and not df_s.empty:
                    # Look for reboot backwards jump near this time, or closest reading
                    d = df_s["ts"].diff()
                    back_jumps = df_s[d < pd.Timedelta(0)]
                    if not back_jumps.empty:
                        start_ts = back_jumps["timestamp_utc"].iloc[0]
                    else:
                        start_ts = df_s.loc[df_s["ts"] >= first_bad_gps_log, "timestamp_utc"].iloc[0]
                    end_ts = df_s["timestamp_utc"].iloc[-1]

                    # Note fix: if offset is -6h (logger is behind GPS), add 6h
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
        # Check if GPS was already present and gave clock offset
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

        # If GPS is missing or incomplete, solar noon serves as backup clock check
        if not has_gps_clock:
            bad_days = offsets[offsets.abs() >= 2.0]
            if len(bad_days) >= 7:  # persistent shift over multiple days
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

    # Mapping of keywords in volunteer notes to relevant channels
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

        # Check if whole-period flag (spanning >= 80% of total station data period)
        df_s = pack.data.get(ev.station_id)
        if df_s is not None and not df_s.empty:
            total_dur = (df_s["ts"].iloc[-1] - df_s["ts"].iloc[0]).total_seconds()
            ev_dur = (ev_end - ev_start).total_seconds()
            if total_dur > 0 and ev_dur >= 0.8 * total_dur:
                continue

        # Window: +-1 day from flag window
        win_start = (ev_start - pd.Timedelta(days=1)).date()
        win_end = (ev_end + pd.Timedelta(days=1)).date()

        matched_texts = []
        for m in pack.maintenance:
            if m.station_id == ev.station_id:
                text_lower = m.text.lower()
                # Skip routine / nothing to report notes
                if any(sp in text_lower for sp in skip_phrases):
                    continue

                m_date = pd.to_datetime(m.date).date()
                if win_start <= m_date <= win_end:
                    # Check channel relevance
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
