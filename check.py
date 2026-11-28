"""Entry point for weather-station data pack checker.
Usage: python check.py <pack_folder>
Writes flags.csv in the current working directory.
"""
import sys

from checker.load import load_pack
from checker.checks import (
    check_timestamps,
    check_impossible_and_spikes,
    check_stuck_sensors,
    check_step_scale_changes,
    check_peer_comparison,
    check_gps,
    check_solar_noon,
    check_maintenance_log,
)
from checker.decide import decide_flags
from checker.write import write_flags


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python check.py <pack_folder>", file=sys.stderr)
        sys.exit(1)

    pack_dir = sys.argv[1]
    pack = load_pack(pack_dir)

    # 1. Run all checks
    raw_events = []
    raw_events.extend(check_timestamps(pack))
    raw_events.extend(check_impossible_and_spikes(pack))
    raw_events.extend(check_stuck_sensors(pack))
    raw_events.extend(check_peer_comparison(pack))
    raw_events.extend(check_step_scale_changes(pack))
    raw_events.extend(check_gps(pack))
    raw_events.extend(check_solar_noon(pack))

    # 2. Attach maintenance log notes within +-3 days
    events_with_maint = check_maintenance_log(pack, raw_events)

    # 3. Apply decision logic to consolidate and classify
    final_flags = decide_flags(pack, events_with_maint)

    # 4. Write flags.csv in current working directory
    write_flags(final_flags, "flags.csv")


if __name__ == "__main__":
    main()
