# noaa-goes-east-gif

GeoColor-style loops of the eastern United States from GOES-East (GOES-19), at night
or from afternoon into night, read straight from NOAA's public bucket with
[VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr), with no cloud compute
and no credentials.

Inspired by the old [fused.io](https://fused.io) website homepage.

- **Satellite data:** the ABI CONUS multiband files (`ABI-L2-MCMIPC`, every 5 minutes)
  in `s3://noaa-goes19`. [VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr)
  opens each netCDF file as byte-range references, so a frame fetches only the bands
  and rows it needs (about 4 MB per band for full CONUS, less for a smaller box).
- **City lights:** NASA's VIIRS Black Marble 2016, requested from
  [GIBS](https://nasa-gibs.github.io/gibs-api-docs/) at run time for the exact box.
  It is the base: offshore lights, faint glow and land shading. Land detail from
  [SUPR-NTL](https://source.coop/mindearth/supr-ntl) (MindEarth, 2025, CC BY 4.0) goes
  on top, the brighter of the two at each pixel, with the lights tinted warm (a
  styling choice for legibility against the clouds, not the color of the lamps). SUPR-NTL
  is read at the level that fits the output, and each output pixel takes the brightest
  source pixel inside it, so small towns stay points.
- **Night layer:** 10.3 µm infrared clouds over the city lights, with a local-contrast
  boost for cloud texture, plus low cloud and fog from the 10.3 minus 3.9 µm
  difference, tinted pale blue.
- **Day layer** (with `--afternoon` or `--day-night`): true color from bands 1 to 3 with
  - a sun-angle correction capped at 80 degrees,
  - a Rayleigh (haze) correction from [pyspectral](https://github.com/pytroll/pyspectral),
    tapered off near the terminator,
  - detail from the 0.5 km red band (`ABI-L2-CMIPC` band 2), area-averaged to the
    output grid and applied as a ratio to all three channels,
  - the CIMSS synthetic green and CIRA's log contrast stretch.

  It blends into the night layer from solar zenith 80 to 88 degrees.

Frames are reprojected to Web Mercator so they line up with common web basemaps.

## Night window

A night loop keeps only frames where the sun is below the horizon over the whole box,
from the last sunset at the west edge to the first sunrise at the east edge. The window
follows the sun, so it handles the season and daylight saving time on its own. A wider
box gives a shorter night: for Texas to Nova Scotia that is about 10 hours in late
October and about 5 hours at the June solstice.

## Usage

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`. Dependencies are in
`pyproject.toml`, pinned to exact versions in `uv.lock` (Python 3.12), and the daily
job installs only what the lockfile says. On the 1st of each month,
`.github/workflows/deps.yml` runs `uv lock --upgrade` on a branch, renders both loops
with it, and merges into `main` only if both pass; a failed upgrade stays on its
`deps/uv-YYYY-MM` branch. To upgrade by hand: `uv lock --upgrade`, render a test
loop, then commit the new `uv.lock`.

```bash
# The last full night, default box
uv run geocolor_night.py --out out/

# A chosen box and night
uv run geocolor_night.py --bbox=-98.57,31.41,-67.52,46.43 --night 2026-10-29 --out out/

# Afternoon into night: 2 hours before sunset reaches the box, through to first light
uv run geocolor_night.py --afternoon 2 --night 2026-10-29 --out out/

# 8 seconds: 2 of afternoon, then dusk and night (what the daily job renders)
uv run geocolor_night.py --seconds 8 --day-seconds 2 --bbox=-112.81,24.31,-66.47,47.11 --out out/

# The last 24 hours, day and night, every 15 minutes
uv run geocolor_night.py --bbox=-126,24,-66,49.9 --width 1920 --day-night --every 15 --out out/
```

| Option | Meaning |
|---|---|
| `--bbox W,S,E,N` | Box in degrees of longitude and latitude |
| `--width` | Output width in pixels (height follows from the box) |
| `--night YYYY-MM-DD` | Eastern date of the evening the night starts |
| `--sun-below` | Solar zenith angle that counts as dark: 90 is sunset, 96 is civil dusk |
| `--every` | Minutes between frames (scans arrive every 5) |
| `--afternoon H` | Start H hours before sunset first reaches the box, end at first light |
| `--seconds`, `--day-seconds` | Fixed-length loop: this many seconds of daylight before sunset first reaches the box, then dusk and night for the rest |
| `--label`, `--label-aspect` | Corner for the time stamp (or `none`), and a viewport shape (W:H) whose centered crop it must stay inside |
| `--day-night`, `--hours` | Rolling window ending now, with the day layer |
| `--no-hires` | Skip the 0.5 km red band detail |
| `--fps` | Playback frames per second (default 11) |
| `--formats` | Comma list of `mp4`, `webp`, `gif` (default `mp4`) |
| `--max-dropped` | Share of frames that may be dropped before the run fails (drops with a known cause don't count) |
| `--reach N` | Steps from a frame's time to look for a good scan (default 1). Higher fills frames in a long gap by holding the nearest good scan |
| `--c07-gaps` | `swap` (default) swaps a scan with gaps in the 3.9 µm band for a neighbor; `untinted` renders it without the low-cloud tint where the band is missing, which makes the tint blink off for that frame where there is low cloud |
| `--start`, `--end` | UTC override for the window |

Outputs in `--out`: `east_night.mp4` (plus `.webp` or `.gif` when asked), `frames/` and
`report.json`. The MP4 is by far the smallest: 3 to 5 MB for a night at 1400 px, about
7.5 MB for a 15 hour afternoon-to-dawn loop. The GIF is 40 MB or more.

A 1400 px night takes about a minute on a laptop and peaks around 1 GB of memory. An
afternoon loop takes about 3 minutes, downloads about 3 GB (daytime frames read the
0.5 km red band) and peaked at 3.6 GB with 4 workers; use `--workers 2` to lower that.
The Rayleigh tables (about 60 MB) download on first use and are cached by pyspectral.

## Bad frames

Scans sometimes arrive with a band missing, which would flash a whole frame. On
GOES-19 we have seen the band present but empty (the 3.9 µm band all fill values, Oct
28, 2026, 09:11 and 09:16 UTC). On GOES-16 a band has also been absent from the file
altogether. NOAA's files drift in other ways too; the
[log kept while indexing the GOES-16 archive](https://gist.github.com/TomNicholas/4c441c1e69ada4d2c1e0abe35262e007#file-goes_data_inconsistencies-md)
lists them, and the checks below cover the ones that can reach a single frame:

- **Listing:** aborted scans (placeholder files whose start and end stamps are equal)
  are skipped, and a scan listed twice or reprocessed keeps only its latest file.
- **Per scan:** a band absent from the file, a file that can't be read (such as a
  corrupted chunk), or a time inside the file more than 10 minutes from its name fails
  the scan. Each band must cover at least 95% of the box,
  the infrared median must be a plausible temperature, and the visible median a
  plausible reflectance; the reason lists every band that fails. A failed scan is
  swapped for the nearest good scan within `--reach` steps, and is not read again for
  a neighboring frame. The grid comes from the first scan that opens.
- **Per frame:** a frame whose mean brightness jumps more than 25% from its neighbors
  is dropped.
- **Per run:** if more than `--max-dropped` (default 10%) of the frames are dropped, the
  run exits with an error and writes no videos, so the daily job keeps the last good
  loop.

`report.json` in the output folder lists every swapped scan, empty slot and dropped
frame, with the reason.

Some failures recur and have a known cause; a rejection that matches one says so in the
log and carries `known_cause` in `report.json`. So far there is one: for a few weeks
around each equinox (late March to mid April, late August to mid September), scans
near satellite midnight (04:30 to 05:20 UTC) come in with a gap that moves through the
scan, in every band, for up to 45 minutes. Those scans are rejected like
any other; frames with no good scan within `--reach` steps are left out of the loop,
and don't count toward `--max-dropped`.

### File forms

NOAA changes the form of the files now and then, without notice in the files
themselves. Each scan's form (variable names, each band's dtype, chunks, codecs and
scaling, projection, grid, global attributes) is hashed, and `report.json` lists the
runs of one form under `scan_forms`, each marked known or new against `forms.json`.
`forms/<form>.json` holds the full description of each known form.

A scan in a form not in `forms.json` is reported in the log, and as an annotation on a
GitHub Actions run (a warning when all its scans rendered, an error when some failed).
The closest known form is the one with the fewest differing items (variables, bands,
attributes), so a file with one band missing is compared with its own era's form. The
report says what differs from it, line by line (for example
`band layouts: chunks (250, 250) -> (52, 2500) in CMI_C01-C16 (16 bands)`), which of
its scans rendered, and why any failed. Scans that fail a check keep their form, so a
new form that breaks reading is still reported. The new form's full description is
saved to `<out>/forms/<form>.json` (in the run's `reports` artifact); to accept the
form, add it to `forms.json` and copy that file to `forms/`. The annotations can be
read as JSON with `gh api repos/<owner>/<repo>/check-runs/<job id>/annotations`.

The run still renders, since each file is read on its own. The GOES-19 forms so far:

| Form | Scans (UTC) | What changed |
|---|---|---|
| test position | 2024-10-10 to 2025-03-20 13:06 | 89.5 W checkout; no files Mar 21 to 31 while the satellite moved |
| operational, tiles | 2025-04-01 19:31 to 2026-07-09 17:11 | 75.2 W: new grid and projection |
| operational, strips | 2026-07-09 17:06 to 2026-11-18 20:21 | `dynamic_algorithm_input_data_container` renamed `algorithm_dynamic_input_data_container`; bands stored in full-width strips, not 250 x 250 tiles; Zlib level 1 raised to 5. GOES-18 changed on the same scan. 17:06 and 17:11 were written in both forms; the later tiles copies are the ones read |
| operational, tiles, new names | 2026-11-18 20:26 on | Bands back in 250 x 250 tiles at Zlib level 1, as before July; the renamed `algorithm_dynamic_input_data_container` stayed |

## Daily job

`.github/workflows/hero.yml` runs every day at 12:30 UTC (8:30 AM EDT / 7:30 AM EST), after the previous
evening's loop has finished. It has no schedule of its own; the Worker in
`watchdog/` starts it (see [Trigger](#trigger)). It renders two 8 second loops of that evening, with no
time stamp burned in. Both are drawn by `experiments/perspective_loop.py` in near-side
perspective (the globe seen from a camera 5,000 km above the center of the box), not
in Web Mercator:

| Name | Box | Frame |
|---|---|---|
| `hero-desktop` | `-113.41,23.44,-61.94,49.12` (Arizona to Nova Scotia), trimmed to the scan (`--fill`) and 78 rows off the top | 1400 x 864 |
| `hero-mobile` | `-89.82,19.4,-68.5,49.99` (Great Lakes to Florida and Cuba) | 1400 x 2164 |

Each uploads to a Cloudflare R2 bucket:

- `hero-<name>.mp4` and a `hero-<name>.jpg` poster frame: the current loop, which the
  site plays. Overwritten each day, with a one hour cache lifetime.
- `archive/<name>/<YYYY-MM-DD>.mp4` and `.jpg`: a dated copy, named for the evening it
  shows. The newest 7 evenings are kept. Older copies are deleted by count, not by
  age, so an outage of any length never empties the archive.

To put an earlier evening back (for example after a loop that passed the checks but
looks wrong), run the workflow by hand with `restore` set to its date, or:

```bash
gh workflow run hero.yml -f restore=2026-10-29
```

Repo settings: secrets `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`,
and the variable `R2_BUCKET`.

### Trigger

GitHub's own schedule started this job hours late (often 7 to 12 hours), skipped
days, or did not start at all, so neither this job nor the monthly upgrade is on it. `watchdog/` is a Cloudflare
Worker that checks the `evening` metadata on the current loops in R2 at 12:30, 15:15
and 18:15 UTC. If either loop is older than last evening and no render is queued or
running, it starts `hero.yml` through the GitHub API. The first check starts the
day's render; the later ones do nothing unless that render failed. At 15:15 and
18:15 UTC it also starts the monthly upgrade (`deps.yml`) if that has no run yet this
month; a failed upgrade counts as this month's run and is not retried. If GitHub has
disabled either workflow, it re-enables it first.

If either loop is two or more evenings behind at the 18:15 UTC check, it starts
`alert.yml`, which opens a "Hero loop is stale" issue as github-actions[bot] (GitHub
emails the repo's watchers about new issues). Once both loops are current again, any
check closes the issue the same way. Whether an alert is open is kept in R2 as
`watchdog/alert.json`, so the alert workflow runs only when that changes.

It needs a fine-grained GitHub token (this repo only, Actions read and write) stored
as the Worker secret `GH_TOKEN`. Deploy with `cd watchdog && npx wrangler deploy`;
see its runs with `npx wrangler tail`.

## When a run fails

The published loop is replaced only after a run succeeds. If a run fails for any
reason (too many bad frames, missing scans, a network error), it writes no video and
the daily job leaves the published file alone, so the last good loop keeps
playing until a later run succeeds.

One outside failure does not fail a run: the city lights. They are a single still
image (Black Marble 2016) fetched from NASA's GIBS map server on every render. The
daily job keeps the last good fetch for each loop in the Actions cache, and when the
server fails, the render uses that copy and puts a warning on the run. Before a loop has a kept
copy, the fetch is tried up to 10 times, 5 seconds apart.

The SUPR-NTL detail is optional in the same way. When Source Cooperative can't be
read, the render uses the NASA image alone, sharpened, and puts a warning on the run.

## Notes

- Pixels outside the GOES-East CONUS scan area are drawn black.
- Data: NOAA GOES-R series on the [AWS Open Data Registry](https://registry.opendata.aws/noaa-goes/);
  NASA Black Marble via GIBS.
