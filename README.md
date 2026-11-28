Mohak Gujarathi
mohak.gujarathi@mitwpu.edu.in
VIDEO-LINK-HERE
Run: python check.py <pack_folder>

## Assumptions

1. All times are UTC. `end_utc` is the last bad reading, inclusive.
2. `keep` rows are written per station, never for "all stations".
3. `correct` is used only when the fix can be worked out from the data itself; otherwise `exclude`.
4. Every threshold is either derived from the data (robust statistics against the station's own history or its peers) or a physical limit with a one-line reason.
5. Maintenance notes add context to a flag but never create one without support from the data.

## What each check does

(to fill in after the build)

## What I did not get to

(to fill in at the end)
