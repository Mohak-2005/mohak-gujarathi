"""Decision engine for weather station checker.
Applies decision rules to classify events into keep, correct, or exclude,
and consolidates overlapping intervals so that each problem has exactly one row.
"""
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from checker.checks import Event
from checker.load import DataPack


def decide_flags(pack: DataPack, events: List[Event]) -> List[Event]:
    """Apply decision rules to consolidate and classify check events.
    - If the same change appears at most peers within +-6 h in the same direction -> keep (real weather).
      Write one keep row per station where a check fired.
    - Else if the fix is exactly derivable from the data -> correct, stating the fix in note.
    - Else -> exclude.
    - Metadata flag: action=correct, note gives the GPS coordinates.
    - One row per problem. Merge adjacent bad readings into one interval.
    """
    if not events:
        return []

    # 1. Separate by station_id and channel
    by_st_ch: Dict[Tuple[str, str], List[Event]] = {}
    for ev in events:
        by_st_ch.setdefault((ev.station_id, ev.channel), []).append(ev)

    consolidated: List[Event] = []

    for (st_id, ch), group in by_st_ch.items():
        # Special handling for channel == 'all':
        # If a clock offset is identified, it explains backwards jumps and duplicate timestamps
        # caused by the clock jumping backwards.
        clock_events = [e for e in group if e.issue == "clock offset" and e.action == "correct"]
        if clock_events:
            clk_ev = clock_events[0]
            # Keep clock offset event and gaps; drop duplicate/backwards jump artifacts caused by the clock jump
            keep_in_all = [clk_ev]
            for e in group:
                if e.issue == "data gap":
                    keep_in_all.append(e)
                elif e.issue == "duplicate timestamps" and e.action == "correct":
                    # Identical duplicates appended at file end (like S08) are distinct from clock jumps
                    keep_in_all.append(e)
            group = keep_in_all

        # Sort group chronologically by start_utc
        group.sort(key=lambda x: str(x.start_utc))

        # Merge overlapping or closely adjacent intervals on the same station and channel
        merged_group: List[Event] = []
        curr = group[0]

        for nxt in group[1:]:
            c_end = pd.to_datetime(curr.end_utc, errors="coerce")
            n_start = pd.to_datetime(nxt.start_utc, errors="coerce")
            n_end = pd.to_datetime(nxt.end_utc, errors="coerce")

            # Check if overlapping or within adjacent window (e.g. <= 2 hours for sensor failure episodes)
            if pd.notna(c_end) and pd.notna(n_start) and n_start <= c_end + pd.Timedelta(hours=2) and curr.action == nxt.action:
                # Merge into one interval
                new_end = max(c_end, n_end).strftime("%Y-%m-%d %H:%M")
                curr.end_utc = new_end
                # Combine issue and note if appropriate
                if curr.issue != nxt.issue:
                    if "physical limit" in curr.issue or "stuck" in curr.issue:
                        curr.issue = "sensor failure"
                # Keep note informative
                if len(nxt.note) > len(curr.note):
                    curr.note = nxt.note
            else:
                merged_group.append(curr)
                curr = nxt
        merged_group.append(curr)

        consolidated.extend(merged_group)

    # 2. Enforce decision rules on action and single-sentence note constraint
    final_flags: List[Event] = []
    seen_keep_stations = set()

    for ev in consolidated:
        # One keep row per station where check fired
        if ev.action == "keep":
            if ev.station_id in seen_keep_stations:
                continue
            seen_keep_stations.add(ev.station_id)

        # Enforce ONE sentence rule on notes
        # Strip internal newlines, ensure ends with a single period
        cleaned_note = " ".join(ev.note.split()).strip()
        if not cleaned_note.endswith("."):
            cleaned_note += "."
        ev.note = cleaned_note

        final_flags.append(ev)

    # Sort deterministically by station_id, start_utc, channel
    final_flags.sort(key=lambda x: (x.station_id, x.start_utc, x.channel))
    return final_flags
