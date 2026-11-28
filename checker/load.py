"""Data loader for weather-station data packs."""
from dataclasses import dataclass
import os
import re
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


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
    stations_path = os.path.join(pack_dir, "stations.csv")
    if not os.path.exists(stations_path):
        raise FileNotFoundError(f"Missing stations.csv in pack folder: {pack_dir}")

    stations = pd.read_csv(stations_path)
    stations["station_id"] = stations["station_id"].astype(str)
    stations = stations.set_index("station_id", drop=False)

    data = {}
    data_dir = os.path.join(pack_dir, "data")
    for st_id in stations["station_id"]:
        st_file = os.path.join(data_dir, f"{st_id}.csv")
        if os.path.exists(st_file):
            df = pd.read_csv(st_file)
            df["ts"] = pd.to_datetime(df["timestamp_utc"], errors="coerce")
            data[st_id] = df
        else:
            data[st_id] = pd.DataFrame()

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
