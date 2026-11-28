"""Writer for flags.csv output."""
import os
import time
from typing import List
import pandas as pd

from checker.checks import Event

COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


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

    df = pd.DataFrame(rows, columns=COLUMNS)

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
