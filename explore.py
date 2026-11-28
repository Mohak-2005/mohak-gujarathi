"""Manual exploration of a weather-station pack. Usage: python explore.py <pack_folder>
Writes plots + summaries to ./explore_out/. Exploration only; this is NOT the checker."""
import sys, re, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

pack = sys.argv[1]; out = "explore_out"; os.makedirs(out, exist_ok=True)
st = pd.read_csv(f"{pack}/stations.csv").set_index("station_id")
ids = sorted(st.index)
data = {}
for s in ids:
    df = pd.read_csv(f"{pack}/data/{s}.csv")
    df["ts"] = pd.to_datetime(df["timestamp_utc"], errors="coerce")
    data[s] = df
chans = [c for c in data[ids[0]].columns if c not in ("timestamp_utc", "ts")]

# 1. STRUCTURE
rows = []
for s, df in data.items():
    d = df["ts"].diff()
    rows.append(dict(station=s, rows=len(df), bad_ts=df.ts.isna().sum(), dup_ts=df.ts.duplicated().sum(),
                     backwards=(d < pd.Timedelta(0)).sum(), gaps=(d > pd.Timedelta(minutes=10)).sum(),
                     nulls=df[chans].isna().sum().sum(), start=df.ts.min(), end=df.ts.max()))
pd.DataFrame(rows).to_csv(f"{out}/1_structure.csv", index=False)
print("== 1 structure ==\n", pd.DataFrame(rows).to_string(index=False))
rng = pd.concat({s: df[chans].agg(["min", "max"]).T for s, df in data.items()}, axis=1)
rng.to_csv(f"{out}/1_ranges.csv"); print("\n== 1 ranges ==\n", rng.to_string())

# 2. FLAT NON-ZERO RUNS + sentinels
print("\n== 2 flat non-zero runs (>=18 samples = 3h+) ==")
for s, df in data.items():
    for c in [x for x in chans if x not in ("rain_mm", "wind_dir_deg")]:
        v = df[c]; same = (v.diff() == 0) & (v != 0)
        grp = (~same).cumsum(); runs = same.groupby(grp).sum()
        for g, n in runs[runs >= 17].items():
            idx = df.index[grp == g]
            print(f"{s} {c} const={v[idx[0]]} n={n+1} {df.ts[idx[0]]} -> {df.ts[idx[-1]]}")
print("\n== 2 most common values per station for temp (sentinels show as odd repeats) ==")
for s, df in data.items():
    print(s, df["temp_c"].value_counts().head(3).to_dict(), "| min/max", df.temp_c.min(), df.temp_c.max())

# 3. PEER DEVIATION (daily, station minus median of others, own offset removed)
print("\n== 3 peer deviation plots ==")
wide = {c: pd.DataFrame({s: df.drop_duplicates("ts").set_index("ts")[c] for s, df in data.items()}) for c in chans}
fig, axes = plt.subplots(len(chans), 1, figsize=(14, 3 * len(chans)), sharex=True)
for ax, c in zip(axes, chans):
    w = wide[c].resample("1D").mean()
    dev = w.sub(w.median(axis=1), axis=0)
    dev = dev - dev.median()          # remove each station's constant offset (elevation etc.)
    dev.plot(ax=ax, legend=False, lw=1); ax.set_title(f"{c}: daily mean minus network median (offset removed)")
axes[0].legend(ids, ncol=8, fontsize=7); plt.tight_layout(); plt.savefig(f"{out}/3_peer_dev.png", dpi=110); plt.close()

# 3b. raw overview per channel
for c in chans:
    fig, axes = plt.subplots(len(ids), 1, figsize=(14, 1.6 * len(ids)), sharex=True)
    for ax, s in zip(axes, ids):
        d = data[s].drop_duplicates("ts"); ax.plot(d.ts, d[c], lw=.5); ax.set_ylabel(s, rotation=0, labelpad=18)
    axes[0].set_title(c); plt.tight_layout(); plt.savefig(f"{out}/overview_{c}.png", dpi=90); plt.close()

# 4. GPS
def dm(v, h):
    d = int(v // 100); x = d + (v - d * 100) / 60
    return -x if h in "SW" else x
print("\n== 4 GPS ==")
gps_rows = []
for s in ids:
    for line in open(f"{pack}/gps/{s}.nmea", errors="ignore"):
        t, _, sent = line.strip().partition(",")
        if not sent.startswith("$GPRMC"): continue
        f = sent.split("*")[0].split(",")
        try: lat, lon = dm(float(f[3]), f[4]), dm(float(f[5]), f[6])
        except ValueError: lat = lon = np.nan
        gdt = pd.to_datetime(f[9] + f[1][:6], format="%d%m%y%H%M%S", errors="coerce")
        gps_rows.append(dict(station=s, log=pd.to_datetime(t), gps=gdt, status=f[2], lat=lat, lon=lon))
g = pd.DataFrame(gps_rows)
g["offset_min"] = (g["log"] - g["gps"]).dt.total_seconds() / 60
g = g.join(st[["lat", "lon"]].rename(columns=lambda x: "meta_" + x), on="station")
g["dist_km"] = np.hypot((g.lat - g.meta_lat) * 111, (g.lon - g.meta_lon) * 111 * np.cos(np.radians(g.meta_lat)))
summ = g.groupby("station").agg(fixes=("status", "size"), no_fix=("status", lambda x: (x != "A").sum()),
                                 median_offset_min=("offset_min", "median"), min_offset=("offset_min", "min"),
                                 max_offset=("offset_min", "max"), median_dist_km=("dist_km", "median"))
print(summ.round(2).to_string()); summ.to_csv(f"{out}/4_gps_summary.csv"); g.to_csv(f"{out}/4_gps_all.csv", index=False)
bad = g[(g.offset_min.abs() > 2) & (g.status == "A")]
print("\nGPS-vs-logger offsets > 2 min (first/last per station):")
print(bad.groupby("station").agg(first=("log", "min"), last=("log", "max"), n=("log", "size"), offset=("offset_min", "median")).to_string())

# 5. SUN / CLOCK: hour of daily GHI peak (UTC) vs expected solar noon
print("\n== 5 solar noon check ==")
for s in ids:
    d = data[s].drop_duplicates("ts").set_index("ts")["ghi_wm2"]
    peak = d.groupby(d.index.date).idxmax().map(lambda t: t.hour + t.minute / 60)
    exp = 12 - st.loc[s, "lon"] / 15
    print(f"{s}: median peak hour UTC {peak.median():.2f} | expected solar noon {exp:.2f} (ignoring eq. of time) | days off >2h: {(abs(peak-exp)>2).sum()}")

# 6. MAINTENANCE LOG
print("\n== 6 maintenance notes ==")
for line in open(f"{pack}/maintenance_log.md", encoding="utf-8"):
    if re.match(r"\d{4}-\d{2}-\d{2}", line): print(line.strip())
print(f"\nDone. See ./{out}/")
