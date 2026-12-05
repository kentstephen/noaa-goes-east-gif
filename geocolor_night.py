"""GeoColor-style loops of the eastern US from GOES-East (GOES-19).

Reads the ABI CONUS multiband files (ABI-L2-MCMIPC) from NOAA's public bucket
through VirtualiZarr, so only the byte ranges of the needed bands and rows are
fetched. City lights come from NASA GIBS (VIIRS Black Marble) at run time, with
land detail from SUPR-NTL on Source Cooperative added on top.

Windows (all follow the sun, which takes care of the season and of daylight
saving time):

    uv run geocolor_night.py --out out/                       # last full night, all dark
    uv run geocolor_night.py --night 2026-10-29 --out out/    # that evening's night
    uv run geocolor_night.py --afternoon 2 --out out/         # 2 h before sunset reaches
                                                              # the box, through to dawn
    uv run geocolor_night.py --day-night --every 15 --out out/  # last 24 hours

Daytime frames get a Rayleigh (haze) correction, a partial sun-angle correction,
detail from the 0.5 km red band (ABI-L2-CMIPC C02), and CIRA's log contrast
stretch. Night clouds get a local-contrast boost.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import resource
import sys
import shutil
import subprocess
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import obstore
import xarray as xr
import zarr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import HTTPStore, S3Store
from PIL import Image, ImageDraw, ImageFont
from pyproj import Proj
from scipy.ndimage import gaussian_filter, map_coordinates
from virtualizarr.parsers import HDFParser
from zarr.storage import ObjectStore

BUCKET = "noaa-goes19"
ORIGIN = f"https://{BUCKET}.s3.amazonaws.com"
PRODUCT = "ABI-L2-MCMIPC"     # all 16 bands at 2 km
HIRES_PRODUCT = "ABI-L2-CMIPC"  # one band per file; C02 (red) is 0.5 km
SAT_ALT_KM = 35786.0
# Super-resolved VIIRS night lights, 2025, about 137 m, with coarser levels (MindEarth, CC BY 4.0).
SUPR_NTL = "https://data.source.coop/mindearth/supr-ntl/supr-ntl-world.zarr"

# Default box, lon/lat: Santa Fe to eastern Maine, the Florida Keys to Lake Superior.
DEFAULT_BBOX = "-106.1143,24.2797,-67.6187,46.5638"
R_EARTH = 6_378_137.0

EASTERN = ZoneInfo("America/New_York")
s3 = S3Store(BUCKET, region="us-east-1", skip_signature=True)
registry = ObjectStoreRegistry({ORIGIN: HTTPStore.from_url(ORIGIN)})


def merc_y(lat: float) -> float:
    return R_EARTH * float(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


class Grid:
    """The output grid: a Web Mercator box from lon/lat bounds, `width` pixels wide."""

    def __init__(self, bbox: str, width: int):
        lon0, lat0, lon1, lat1 = map(float, bbox.split(","))
        self.xmin, self.xmax = R_EARTH * np.radians(lon0), R_EARTH * np.radians(lon1)
        self.ymin, self.ymax = merc_y(lat0), merc_y(lat1)
        self.width = width
        self.height = round(width * (self.ymax - self.ymin) / (self.xmax - self.xmin))

    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.xmin + (np.arange(self.width) + 0.5) * (self.xmax - self.xmin) / self.width
        y = self.ymax - (np.arange(self.height) + 0.5) * (self.ymax - self.ymin) / self.height
        xx, yy = np.meshgrid(x, y)
        return np.degrees(xx / R_EARTH), np.degrees(np.arctan(np.sinh(yy / R_EARTH)))

    def city_lights(self) -> np.ndarray:
        """The night lights for the box, as float RGB in 0..1.

        NASA's Black Marble image is the base: it has the offshore lights, the faint
        glow and the land shading. SUPR-NTL adds land detail on top, the brighter of
        the two at each pixel. When SUPR-NTL can't be read, the NASA image is
        sharpened and used alone.
        """
        base = self.nasa_lights()
        try:
            detail = self.land_detail()
        except Exception as e:
            _annotate("warning", "City lights without the SUPR-NTL detail",
                      [describe_error(e), "Used the NASA image alone, sharpened."])
            return warm_lights(np.clip(unsharp(base, sigma=(1.2, 1.2, 0), amount=0.9), 0, 1))
        return np.maximum(warm_lights(base), light_color(detail))

    def land_detail(self) -> np.ndarray:
        """SUPR-NTL radiance (nW/cm2/sr, 0 to 200) on the output grid.

        Each output pixel takes the brightest source pixel inside it, not the average,
        so a small town stays a point instead of fading into its dark surroundings.
        """
        root = zarr.open_group(
            ObjectStore(HTTPStore.from_url(SUPR_NTL, client_options={"timeout": "60s"}),
                        read_only=True), mode="r")
        lon0, lon1 = np.degrees(self.xmin / R_EARTH), np.degrees(self.xmax / R_EARTH)
        lat0, lat1 = (np.degrees(np.arctan(np.sinh(y / R_EARTH))) for y in (self.ymin, self.ymax))
        # The coarsest level that still puts more than one source pixel in every
        # output pixel. Mercator pixels are shortest, in degrees, at the highest latitude.
        need = 0.6 * (lon1 - lon0) / self.width * np.cos(np.radians(max(abs(lat0), abs(lat1))))
        levels = root.attrs["multiscales"]["layout"]
        level = next((v for v in reversed(levels) if v["spatial:transform"][0] <= need), levels[0])
        dx, _, x0, _, dy, y0 = level["spatial:transform"]
        rows_all, cols_all = level["spatial:shape"]
        c0, c1 = max(int((lon0 - x0) / dx), 0), min(int(np.ceil((lon1 - x0) / dx)), cols_all)
        r0, r1 = max(int((lat1 - y0) / dy), 0), min(int(np.ceil((lat0 - y0) / dy)), rows_all)
        src = np.nan_to_num(root[level["asset"]]["me-DNB"][0, r0:r1, c0:c1])

        # Output column and row of each source column and row.
        lons = x0 + (c0 + np.arange(src.shape[1]) + 0.5) * dx
        lats = y0 + (r0 + np.arange(src.shape[0]) + 0.5) * dy
        fx = (R_EARTH * np.radians(lons) - self.xmin) / (self.xmax - self.xmin) * self.width
        fy = ((self.ymax - R_EARTH * np.log(np.tan(np.pi / 4 + np.radians(lats) / 2)))
              / (self.ymax - self.ymin) * self.height)
        col, row = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ok_c, ok_r = (col >= 0) & (col < self.width), (row >= 0) & (row < self.height)
        by_row = np.zeros((self.height, int(ok_c.sum())), "float32")
        np.maximum.at(by_row, row[ok_r], src[ok_r][:, ok_c])
        out = np.zeros((self.width, self.height), "float32")
        np.maximum.at(out, col[ok_c], by_row.T)
        # A tight box can have output pixels smaller than the finest source pixels.
        # Those get the source pixel they sit in.
        near_c = np.clip(np.searchsorted(fx, np.arange(self.width) + 0.5), 0, src.shape[1] - 1)
        near_r = np.clip(np.searchsorted(fy, np.arange(self.height) + 0.5), 0, src.shape[0] - 1)
        return np.maximum(out.T, src[np.ix_(near_r, near_c)])

    def nasa_lights(self) -> np.ndarray:
        """VIIRS Black Marble 2016 for the box, as float RGB in 0..1."""
        box =",".join(f"{v:.0f}" for v in (self.xmin, self.ymin, self.xmax, self.ymax))
        url = (
            "https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap"
            "&VERSION=1.3.0&LAYERS=VIIRS_Black_Marble&STYLES=&CRS=EPSG:3857"
            f"&BBOX={box}&WIDTH={self.width}&HEIGHT={self.height}"
            "&FORMAT=image/png&TIME=2016-01-01"
        )
        # The image is the same every day, so when the map server fails, the copy kept
        # from the last good fetch of this box stands in. Kept only where
        # CITY_LIGHTS_DIR is set (the daily job).
        keep = os.environ.get("CITY_LIGHTS_DIR")
        kept = Path(keep) / f"{box.replace(',', '_')}_{self.width}x{self.height}.png" if keep else None
        # With no kept copy the fetch is the only source, so it is tried several times:
        # the server has answered most requests with an error and some with the image
        # within the same minute.
        tries = 1 if kept and kept.exists() else 10
        for n in range(1, tries + 1):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    data = r.read()
                try:
                    im = Image.open(io.BytesIO(data)).convert("RGB")
                except Exception:
                    # The server answers 200 with an HTML message when it has an error.
                    said = " ".join(re.sub(r"<[^>]+>", " ", data[:500].decode("utf-8", "replace")).split())
                    raise RuntimeError(f"the map server sent no image: {said}") from None
                break
            except Exception as e:
                why = describe_error(e)
                if n < tries:
                    print(f"  city lights, try {n} of {tries}: {why}", flush=True)
                    time.sleep(5)
        else:
            if not (kept and kept.exists()):
                raise SystemExit(f"city lights: {why}; {tries} tries and no kept copy of this box "
                                 f"to use ({url})")
            _annotate("warning", "City lights came from the kept copy", [why, f"Used {kept}."])
            return np.asarray(Image.open(kept).convert("RGB"), dtype="float32") / 255
        if kept:
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(data)
        return np.asarray(im, dtype="float32") / 255


# ---------------------------------------------------------------- listing

def list_keys(product: str, start: datetime, end: datetime) -> list[str]:
    keys: list[str] = []
    hour = start.replace(minute=0, second=0, microsecond=0)
    while hour <= end:
        for batch in obstore.list(s3, prefix=f"{product}/{hour:%Y/%j/%H}/"):
            keys += [o["path"] for o in batch]
        hour += timedelta(hours=1)
    return usable_keys(keys)


STAMPS = re.compile(r"-(M\d[A-Z0-9]*)_G\d+_s(\d{14})_e(\d{14})_c(\d{14})")


def usable_keys(keys: list[str]) -> list[str]:
    """Drop aborted scans and duplicate listings, sorted by scan start.

    An aborted scan leaves a placeholder file whose start and end stamps are equal.
    A scan listed twice (NOAA has put the same file under two prefixes, and a
    reprocessed file shares its scan start) keeps only the latest created file.
    """
    latest: dict[tuple[str, str], tuple[str, str]] = {}
    for k in keys:
        m = STAMPS.search(k)
        if m is None:
            continue
        mode, s, e, c = m.groups()
        if s == e:
            print(f"aborted scan skipped: {k.rsplit('/', 1)[-1]}")
            continue
        band = mode[2:]  # "C02" in a single-band file's mode token, "" in the multiband files
        if (band, s) not in latest or c > latest[(band, s)][0]:
            latest[(band, s)] = (c, k)
    return sorted((k for _, k in latest.values()), key=lambda k: STAMPS.search(k).group(2))


def list_scans(start: datetime, end: datetime, every_min: int, reach: int = 1) -> list[list[str]]:
    """One slot per frame time, every `every_min` minutes from `start`.

    Each slot lists the scans within `reach` steps of its time, nearest first, so a
    bad scan can be swapped for a neighbor (two bad scans in a row happen). A slot
    with no scans (an outage) is left out.
    """
    step = timedelta(minutes=every_min)
    span = step * reach
    keys = [k for k in list_keys(PRODUCT, start - span, end + span)
            if start - span <= scan_start(k) <= end + span]
    slots, t = [], start
    while t <= end:
        near = [k for k in keys if abs(scan_start(k) - t) <= span]
        if near:
            slots.append(sorted(near, key=lambda k: abs(scan_start(k) - t)))
        else:
            print(f"no scan near {t:%Y-%m-%d %H:%M} UTC, slot skipped")
        t += step
    return slots


def hires_red_keys(start: datetime, end: datetime) -> dict[str, str]:
    """0.5 km red band files by scan start stamp, to pair with the multiband files."""
    out = {}
    for k in list_keys(HIRES_PRODUCT, start - timedelta(minutes=15), end + timedelta(minutes=15)):
        if "M6C02_" in k or "M3C02_" in k:
            out[k.split("_s")[1][:13]] = k
    return out


def scan_start(key: str) -> datetime:
    stamp = key.split("_s")[1][:13]
    return datetime.strptime(stamp, "%Y%j%H%M%S").replace(tzinfo=timezone.utc)


def open_scan(key: str) -> xr.Dataset:
    ms = HDFParser()(url=f"{ORIGIN}/{key}", registry=registry)
    return xr.open_zarr(ms, consolidated=False, zarr_format=3, decode_times=False)


J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


def check_time(ds: xr.Dataset, key: str) -> None:
    """The scan time inside the file must match the file name. An aborted scan's
    placeholder carries a time near 2000-01-01."""
    if "t" not in ds:
        return
    t = J2000 + timedelta(seconds=float(ds["t"].values))
    if abs(t - scan_start(key)) > timedelta(minutes=10):
        raise BadScan(f"time inside the file ({t:%Y-%m-%d %H:%M} UTC) does not match its name")


# Global attributes that change every scan, or with NOAA's operations (which of its
# processing clusters made the file). The rest describe the file's form.
VOLATILE_ATTRS = {"date_created", "time_coverage_start", "time_coverage_end", "id",
                  "dataset_name", "timeline_id", "orbital_slot_comment"}
OPERATIONAL_ATTRS = {"production_cluster", "production_site", "production_environment"}
FORMS_FILE = Path(__file__).with_name("forms.json")
# Full description of each known form (forms/<form>.json), so a new form can be
# described by what differs, not only by its hash.
FORMS_DIR = Path(__file__).with_name("forms")
LAYOUT_FIELDS = ("dtype", "chunks", "compressors", "serializer", "fill_value")
SCALING_FIELDS = ("scale_factor", "add_offset", "_FillValue", "units")


def _short_hash(o) -> str:
    return hashlib.sha1(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:10]


def form_detail(ds: xr.Dataset) -> dict:
    """Each part of a file's form as plain JSON, from metadata already read:
    variable names, each band's storage (dtype, chunks, codecs) and scaling, the
    projection, the grid, and the global attributes that do not change per scan."""
    bands = sorted(n for n in ds.data_vars if n[:5] in ("CMI_C", "DQF_C"))
    layout = {n: [str(ds[n].encoding.get(k)) for k in LAYOUT_FIELDS] for n in bands}
    scaling = {n: [str(ds[n].encoding.get(k, ds[n].attrs.get(k))) for k in SCALING_FIELDS]
               for n in bands if n.startswith("CMI_")}
    proj = dict(ds["goes_imager_projection"].attrs) if "goes_imager_projection" in ds else {}
    grid = [ds.sizes.get("x"), ds.sizes.get("y")]
    if "x" in ds and "y" in ds:
        grid += [round(float(ds.x[0]), 6), round(float(ds.y[0]), 6)]
    attrs = {k: v for k, v in ds.attrs.items() if k not in VOLATILE_ATTRS | OPERATIONAL_ATTRS}
    detail = {"variables": sorted(ds.variables), "band layouts": layout, "band scaling": scaling,
              "projection": proj, "grid": grid, "global attrs": attrs}
    # Through JSON once, so numpy values compare equal to the stored copies.
    return json.loads(json.dumps(detail, default=str))


def form_hashes(detail: dict) -> dict[str, str]:
    parts = {k: _short_hash(v) for k, v in detail.items()}
    return {"form": _short_hash(parts), **parts}


def scan_form(ds: xr.Dataset) -> dict[str, str]:
    """Short hashes of each part of a file's form, and of the whole.

    NOAA changes the form of the files now and then (variable names, chunk layout,
    projection, scaling). Each run of one form is an era; a scan in a new form shows
    up in the log and report.json, so a change is noticed when it lands.
    """
    return form_hashes(form_detail(ds))


def _clip(v, n: int = 100) -> str:
    s = v if isinstance(v, str) else json.dumps(v)
    return s if len(s) <= n else s[:n - 3] + "..."


def _changed(a, b, n: int = 100) -> str:
    """'a -> b', with long values cut to the part that differs plus some context."""
    a, b = (v if isinstance(v, str) else json.dumps(v) for v in (a, b))
    if len(a) <= n and len(b) <= n:
        return f"{a} -> {b}"
    pre = 0
    while pre < min(len(a), len(b)) and a[pre] == b[pre]:
        pre += 1
    suf = 0
    while suf < min(len(a), len(b)) - pre and a[-1 - suf] == b[-1 - suf]:
        suf += 1
    ctx = 30
    def cut(v: str) -> str:
        lo, hi = max(pre - ctx, 0), min(len(v) - suf + ctx, len(v))
        return ("..." if lo else "") + v[lo:hi] + ("..." if hi < len(v) else "")
    return f"{cut(a)} -> {cut(b)}"


def _band_list(names: list[str]) -> str:
    """CMI_C01, CMI_C02, ... CMI_C16 -> "CMI_C01-C16"."""
    groups: dict[str, list[int]] = {}
    for n in names:
        groups.setdefault(n[:5], []).append(int(n[5:]))
    out = []
    for prefix, nums in groups.items():
        nums.sort()
        lo = prev = nums[0]
        for x in nums[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            out.append(f"{prefix}{lo:02d}" + (f"-C{prev:02d}" if prev != lo else ""))
            if x is not None:
                lo = prev = x
    return ", ".join(out) + f" ({len(names)} bands)"


def form_differences(old: dict, new: dict) -> list[str]:
    """What differs between two form details, one line per change."""
    out = []
    ov, nv = set(old.get("variables", [])), set(new.get("variables", []))
    if nv - ov:
        out.append(f"variables added: {', '.join(sorted(nv - ov))}")
    if ov - nv:
        out.append(f"variables removed: {', '.join(sorted(ov - nv))}")
    for part, fields in (("band layouts", LAYOUT_FIELDS), ("band scaling", SCALING_FIELDS)):
        o, n = old.get(part, {}), new.get(part, {})
        changes: dict[tuple, list[str]] = {}
        for b in sorted(set(o) & set(n)):  # bands in only one are under variables
            for f, a, c in zip(fields, o[b], n[b]):
                if a != c:
                    changes.setdefault((f, a, c), []).append(b)
        for (f, a, c), bands in changes.items():
            out.append(f"{part}: {f} {_changed(a, c)} in {_band_list(bands)}")
    for part in ("projection", "global attrs"):
        o, n = old.get(part, {}), new.get(part, {})
        for k in sorted(set(o) | set(n)):
            if k not in o:
                out.append(f"{part}: {k} added, {_clip(n[k])}")
            elif k not in n:
                out.append(f"{part}: {k} removed, was {_clip(o[k])}")
            elif o[k] != n[k]:
                out.append(f"{part}: {k} {_changed(o[k], n[k])}")
    if old.get("grid") != new.get("grid"):
        out.append(f"grid (x size, y size, first x, first y): {old.get('grid')} -> {new.get('grid')}")
    for part in sorted(set(old) ^ set(new)):
        out.append(f"part {part!r} only in the {'new' if part in new else 'known'} form")
    return out


def known_forms() -> dict[str, dict]:
    """forms.json, each entry with its stored detail if forms/<form>.json exists."""
    known = json.loads(FORMS_FILE.read_text()) if FORMS_FILE.exists() else {}
    for h, entry in known.items():
        path = FORMS_DIR / f"{h}.json"
        if path.exists():
            entry["detail"] = json.loads(path.read_text())
    return known


def form_distance(a: dict, b: dict) -> int:
    """How many things differ between two form details: variables added or removed,
    bands whose storage or scaling differs, projection and global attributes, the grid.

    Counted per item, not per part: a file with one band missing differs from its own
    era's form by that band alone, but from another era's form by the band and every
    band whose chunks or codecs changed between the eras."""
    n = len(set(a.get("variables", [])) ^ set(b.get("variables", [])))
    for part in ("band layouts", "band scaling", "projection", "global attrs"):
        pa, pb = a.get(part, {}), b.get(part, {})
        n += sum(pa.get(k) != pb.get(k) for k in set(pa) & set(pb))
        if part in ("projection", "global attrs"):
            n += len(set(pa) ^ set(pb))  # bands in only one are counted under variables
    n += a.get("grid") != b.get("grid")
    n += len(set(a) ^ set(b))
    return n


def closest_known(detail: dict, known: dict[str, dict]) -> tuple[str, dict] | None:
    """The known form with the fewest differences; ties go to the newest era."""
    cands = []
    for h, entry in known.items():
        if "detail" in entry:
            n_diff = form_distance(entry["detail"], detail)
            cands.append((n_diff, entry.get("last_scan_utc") is not None,
                          entry.get("first_scan_utc") or "", h))
    if not cands:
        return None
    cands.sort(key=lambda c: c[2], reverse=True)  # newest era first among equals
    h = min(cands, key=lambda c: c[:2])[3]
    return h, known[h]


def scan_stamp(name: str) -> str:
    """The start stamp of a scan file name, for time order across scan modes."""
    return name.split("_s", 1)[1][:14] if "_s" in name else name


def form_runs(results: list[dict]) -> list[dict]:
    """Consecutive scans in one form, in time order, rendered or rejected, each
    marked known or new against forms.json. A new form carries what differs from
    the closest known form."""
    known = known_forms()
    seen = []  # (scan, form, rejection reason or None)
    for r in results:
        for rej in r["rejected"]:
            if rej.get("form") and not rej.get("repeat"):
                seen.append((rej["scan"], rej["form"], rej["reason"]))
        if r.get("form"):
            seen.append((r["scan"], r["form"], None))
    runs = []
    for scan, f, reason in sorted(seen, key=lambda t: scan_stamp(t[0])):
        if not (runs and runs[-1]["form"] == f["form"]):
            prev = runs[-1] if runs else None
            entry = known.get(f["form"], {})
            run = {"form": f["form"], "known": f["form"] in known, "era": entry.get("era"),
                   "first_scan": scan, "last_scan": scan, "scans": 0, "rendered": 0,
                   "rejected": [],
                   "previous_form": prev["form"] if prev else None,
                   "previous_scan": prev["last_scan"] if prev else None,
                   "changed_from_previous": [k for k in f["parts"]
                                             if prev and prev["parts"][k] != f["parts"][k]],
                   "parts": f["parts"]}
            if not run["known"]:
                match = closest_known(f["detail"], known)
                if match:
                    h, e = match
                    run["closest_known"] = {"form": h, "era": e.get("era")}
                    run["differences"] = form_differences(e["detail"], f["detail"])
                if prev and prev["form"] in known and "detail" in known[prev["form"]] \
                        and prev["form"] != run.get("closest_known", {}).get("form"):
                    run["differences_from_previous"] = form_differences(
                        known[prev["form"]]["detail"], f["detail"])
                run["detail"] = f["detail"]
            runs.append(run)
        run = runs[-1]
        run["last_scan"], run["scans"] = scan, run["scans"] + 1
        if reason is None:
            run["rendered"] += 1
        else:
            run["rejected"].append({"scan": scan, "reason": reason})
    return runs


def describe_error(e: BaseException) -> str:
    """Exception type and message, where it was raised, and where in this script."""
    frames = traceback.extract_tb(e.__traceback__)
    # Some libraries append a long debug dump after a blank line; keep the summary.
    msg = f"{type(e).__name__}: {_clip(str(e).split(chr(10) * 2)[0].strip(), 300)}"
    if frames:
        f = frames[-1]
        msg += f" (raised at {Path(f.filename).name}:{f.lineno} in {f.name}"
        own = [f for f in frames if f.filename == __file__]
        if own and own[-1] is not frames[-1]:
            msg += f", from {own[-1].name} line {own[-1].lineno}: {own[-1].line}"
        msg += ")"
    cause = e.__cause__ or e.__context__
    if cause is not None:
        msg += f"; caused by {type(cause).__name__}: {_clip(str(cause).split(chr(10) * 2)[0], 200)}"
    return msg


def read_bands(key: str, sampler: Sampler, names: list[str]) -> tuple[dict[str, np.ndarray], dict]:
    """The named bands over the box, warped to the output grid, and the file's form.

    Anything wrong with the file itself (a band absent, a corrupted chunk, a missing
    attribute) becomes BadScan, so the scan is swapped for a neighbor rather than
    stopping the run.
    """
    form = None
    try:
        ds = open_scan(key)
        detail = form_detail(ds)
        parts = form_hashes(detail)
        form = {"form": parts.pop("form"), "parts": parts, "detail": detail}
        check_time(ds, key)
        if sampler.key != (float(ds.x[0]), float(ds.y[0]), ds.sizes["x"], ds.sizes["y"]):
            raise BadScan(f"scan grid {ds.sizes['x']} x {ds.sizes['y']} from "
                          f"({float(ds.x[0]):.6f}, {float(ds.y[0]):.6f}) differs from the first "
                          f"scan's {sampler.key[2]} x {sampler.key[3]} from "
                          f"({sampler.key[0]:.6f}, {sampler.key[1]:.6f})")
        absent = [n for n in names if f"CMI_{n}" not in ds]
        if absent:
            raise BadScan(f"{', '.join(f'CMI_{n}' for n in absent)} absent from the file")
        win = sampler.window(ds)
        return {n: sampler.warp(win[f"CMI_{n}"].values) for n in names}, form
    except BadScan as e:
        e.form = e.form or form
        raise
    except Exception as e:
        stage = "opening the file" if form is None else "reading the bands"
        raise BadScan(f"unreadable while {stage}: {describe_error(e)}", form=form) from e


# ---------------------------------------------------------------- geometry

def solar_zenith(lat: np.ndarray, lon: np.ndarray, when: datetime) -> np.ndarray:
    """NOAA low-precision solar position, good to a fraction of a degree."""
    doy = when.timetuple().tm_yday
    g = 2 * np.pi / 365 * (doy - 1 + (when.hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    minutes = when.hour * 60 + when.minute + when.second / 60
    ha = np.radians((minutes + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(cz, -1, 1)))


class Sampler:
    """Maps the output grid to fractional rows and columns of an ABI fixed grid."""

    def __init__(self, ds: xr.Dataset, lon: np.ndarray, lat: np.ndarray):
        p = ds["goes_imager_projection"].attrs
        h = p["perspective_point_height"]
        self.sat_lon = float(p["longitude_of_projection_origin"])
        proj = Proj(proj="geos", h=h, lon_0=self.sat_lon, sweep="x",
                    a=p["semi_major_axis"], b=p["semi_minor_axis"])
        gx, gy = proj(lon, lat)
        gx, gy = np.asarray(gx) / h, np.asarray(gy) / h
        xs, ys = ds["x"].values, ds["y"].values
        col = (gx - xs[0]) / (xs[1] - xs[0])
        row = (gy - ys[0]) / (ys[1] - ys[0])
        # Source pixels per output pixel, for anti-aliasing finer grids.
        self.step = float(np.nanmedian(np.abs(np.diff(col, axis=1))))
        pad = 2
        self.r0 = max(int(np.floor(np.nanmin(row))) - pad, 0)
        self.r1 = min(int(np.ceil(np.nanmax(row))) + pad, len(ys))
        self.c0 = max(int(np.floor(np.nanmin(col))) - pad, 0)
        self.c1 = min(int(np.ceil(np.nanmax(col))) + pad, len(xs))
        # Output pixels outside the scan sector (or off the disk) get no data.
        self.valid = (np.isfinite(row) & np.isfinite(col) & (row >= 0) & (row <= len(ys) - 1)
                      & (col >= 0) & (col <= len(xs) - 1))
        self.coords = np.nan_to_num(np.stack([row - self.r0, col - self.c0]))
        self.key = (float(xs[0]), float(ys[0]), len(xs), len(ys))

    def window(self, ds: xr.Dataset) -> xr.Dataset:
        return ds.isel(y=slice(self.r0, self.r1), x=slice(self.c0, self.c1))

    def warp(self, a: np.ndarray) -> np.ndarray:
        return map_coordinates(a, self.coords, order=1, mode="nearest").astype("float32")


class Geometry:
    """Satellite viewing angles for the output grid. They do not change between scans."""

    def __init__(self, lon: np.ndarray, lat: np.ndarray, sat_lon: float):
        from pyorbital.orbital import get_observer_look

        self.lon, self.lat = lon, lat
        az, el = get_observer_look(np.full_like(lon, sat_lon), np.zeros_like(lon),
                                   np.full_like(lon, SAT_ALT_KM), datetime(2026, 1, 1),
                                   lon, lat, np.zeros_like(lon))
        self.sat_zenith = (90.0 - el).astype("float32")
        self.sat_azimuth = az.astype("float32")

    def azimuth_diff(self, when: datetime) -> np.ndarray:
        from pyorbital.astronomy import get_alt_az

        _, sun_az = get_alt_az(when.replace(tzinfo=None), self.lon, self.lat)
        d = np.abs(np.degrees(sun_az) - self.sat_azimuth) % 360
        return np.minimum(d, 360 - d).astype("float32")


_rayleigh = None
_rayleigh_lock = threading.Lock()


def rayleigh():
    """pyspectral's Rayleigh tables, downloaded once (about 60 MB) and cached on disk."""
    global _rayleigh
    with _rayleigh_lock:
        if _rayleigh is None:
            from pyspectral.rayleigh import Rayleigh
            from pyspectral.utils import download_luts

            try:
                _rayleigh = Rayleigh("GOES-19", "abi", atmosphere="us-standard",
                                     aerosol_type="rayleigh_only")
            except Exception:
                download_luts(aerosol_types=["rayleigh_only"])
                _rayleigh = Rayleigh("GOES-19", "abi", atmosphere="us-standard",
                                     aerosol_type="rayleigh_only")
        return _rayleigh


# ---------------------------------------------------------------- quality checks

class BadScan(ValueError):
    """A scan that fails a quality check and should not become a frame. Carries the
    file's form when it was read, so a new form that fails is still reported."""

    def __init__(self, msg: str, form: dict | None = None):
        super().__init__(msg)
        self.form = form


# Share of the box a band may be missing before the scan is rejected. A failed band
# arrives as all fill values, so the real cases are far above this.
MAX_MISSING = 0.05
# Plausible brightness temperatures, kelvin, for the median over the box.
BT_RANGE = (180.0, 320.0)
# Plausible reflectance factors for the median over the box. Catches a band whose
# scaling attributes are missing or changed, which would leave raw counts.
REFL_RANGE = (-0.05, 1.5)


def check_band(name: str, a: np.ndarray, valid: np.ndarray) -> None:
    vals = a[valid]
    missing = float(np.mean(~np.isfinite(vals))) if vals.size else 1.0
    if missing > MAX_MISSING:
        raise BadScan(f"{name} missing over {missing:.0%} of the box")
    med = float(np.nanmedian(vals))
    if name in ("C07", "C13") and not BT_RANGE[0] <= med <= BT_RANGE[1]:
        raise BadScan(f"{name} median {med:.1f} K is outside {BT_RANGE}")
    if name in ("C01", "C02", "C03") and not REFL_RANGE[0] <= med <= REFL_RANGE[1]:
        raise BadScan(f"{name} median reflectance {med:.2f} is outside {REFL_RANGE}")


# Near the equinoxes, GOES-19 CONUS scans around satellite midnight (about 05:00 UTC)
# come in with a gap that moves through the scan, in every band, for up to 45
# minutes. In a weekly sample from Oct 2024 to Oct 2026 every such scan fell at 04:31
# to 05:21 UTC between Mar 26 and Apr 16 or Aug 27 and Sep 17. The windows below run
# to the nearest sampled days without it. Likely the sun near the imager's view.
EQUINOX_GAP_HOURS = (4, 5)
EQUINOX_GAP_DATES = (((3, 20), (4, 22)), ((8, 21), (9, 23)))


def known_cause(when: datetime, reason: str) -> str | None:
    """A known cause for a rejection, when its time and kind match one."""
    md = (when.month, when.day)
    if (" missing over " in reason and when.hour in EQUINOX_GAP_HOURS
            and any(lo <= md <= hi for lo, hi in EQUINOX_GAP_DATES)):
        return ("equinox-season gap near satellite midnight, seen every spring and fall "
                "at 04:30 to 05:20 UTC; not a new fault")
    return None


def brightness_outliers(means: list[float], tol: float = 0.25) -> list[int]:
    """Frames whose mean brightness jumps from the median of the 3 frames either side."""
    bad = []
    for i, m in enumerate(means):
        nb = means[max(0, i - 3):i] + means[i + 1:i + 4]
        if nb:
            med = float(np.median(nb))
            if med > 0 and abs(m - med) / med > tol:
                bad.append(i)
    return bad


# ---------------------------------------------------------------- compositing

def unsharp(a: np.ndarray, sigma: float | tuple, amount: float) -> np.ndarray:
    """Local contrast: push each pixel away from its blurred neighborhood."""
    return a + amount * (a - gaussian_filter(a, sigma))


def light_color(radiance: np.ndarray) -> np.ndarray:
    """SUPR-NTL radiance to warm RGB: gold where dim, pale gold where bright.

    Log scaled, then steepened so dim light falls toward black and a lit pixel
    stands out from its neighbors. The floor drops the values the dataset itself
    marks as unreliable.
    """
    floor, top = np.log1p(1.5), np.log1p(200)
    t = np.clip((np.log1p(radiance) - floor) / (top - floor), 0, 1) ** 1.5
    return soften(np.stack([t ** 0.75, 0.93 * t ** 0.95, 0.58 * t ** 2.1], axis=-1), LIGHT_SOFTEN)


def warm_lights(rgb: np.ndarray) -> np.ndarray:
    """Tint the lit parts of the NASA image warmer and leave its dark land and sea alone."""
    lit = np.clip((rgb.max(axis=-1) - 0.25) / 0.45, 0, 1)[..., None]
    return soften(rgb * (1 + lit * (np.array([1.0, 0.96, 0.66], "float32") - 1)), LIGHT_SOFTEN * lit)


# How far the lights are pulled from full gold toward gray, 0 to 1. The hue is gold,
# not orange: green sits close to red in both tints. It stays warm, which keeps the
# lights apart from white cloud and blue fog; less saturation keeps the many small
# towns from reading as colored speckle.
LIGHT_SOFTEN = 0.45


def soften(rgb: np.ndarray, amount: float | np.ndarray) -> np.ndarray:
    """Less saturated by `amount` (0 to 1), at the same brightness."""
    gray = (rgb @ np.array([0.2126, 0.7152, 0.0722], "float32"))[..., None]
    return gray + (1 - amount) * (rgb - gray)


def cira_stretch(pct: np.ndarray) -> np.ndarray:
    """CIRA's log stretch for true color (as in satpy), reflectance in percent to 0..1."""
    log_root = np.log10(0.0223)
    denom = (1.0 - log_root) * 0.75
    return (np.log10(np.clip(pct * 0.01, 1e-6, None)) - log_root) / denom


def night_layer(bands: dict[str, np.ndarray], lights: np.ndarray) -> np.ndarray:
    # IR clouds over city lights. Cold tops are opaque and bright. The local-contrast
    # boost brings out cloud texture without moving the overall temperature ramp.
    t13 = unsharp(bands["C13"], sigma=2.5, amount=0.9)
    # The ramp starts below clear-ground temperature so open land and sea stay dark.
    ir = np.clip((274 - t13) / (274 - 215), 0, 1)
    cloud_alpha = np.clip(ir * 1.6, 0, 1) ** 0.8
    cloud_gray = (0.40 + 0.60 * ir ** 0.85)[..., None]
    night = lights * (1 - cloud_alpha[..., None]) + cloud_gray * cloud_alpha[..., None]

    # Low cloud and fog: warm, so IR misses it, but the 10.3 - 3.9 um difference
    # is positive over water clouds at night. Tinted pale blue, as in GeoColor.
    btd = bands["C13"] - bands["C07"]
    low = np.clip((btd - 1.0) / 4.0, 0, 1) * (1 - cloud_alpha) * 0.55
    return night * (1 - low[..., None]) + low[..., None] * np.array([0.62, 0.72, 0.85])


def day_layer(bands: dict[str, np.ndarray], sza: np.ndarray, geom: Geometry,
              when: datetime, red_ratio: np.ndarray | None) -> np.ndarray:
    r, b, nir = bands["C02"] * 100, bands["C01"] * 100, bands["C03"] * 100  # percent

    # Sun-angle correction, capped at 80 degrees so the low sun near the terminator
    # keeps some of its natural fall-off.
    f = (1 / np.cos(np.radians(np.minimum(sza, 80.0)))).astype("float32")
    r, b, nir = r * f, b * f, nir * f

    # Rayleigh: remove the blue haze scattered by the air itself. Relaxed over
    # bright cloud, where the scattering is hidden, and tapered off from solar
    # zenith 70 to 88, where the full correction overshoots and turns land yellow.
    ray = rayleigh()
    azd = geom.azimuth_diff(when)
    sz = np.minimum(sza, 88.0).astype("float32")
    taper = np.clip((88.0 - sza) / 18.0, 0, 1).astype("float32")
    b = np.clip(b - taper * ray.get_reflectance(sz, geom.sat_zenith, azd, 0.47, r), 0, None)
    r = np.clip(r - taper * ray.get_reflectance(sz, geom.sat_zenith, azd, 0.64, r), 0, None)

    # Detail from the 0.5 km red band, applied to all three channels.
    if red_ratio is not None:
        r, b, nir = r * red_ratio, b * red_ratio, nir * red_ratio

    g = 0.45 * r + 0.45 * b + 0.1 * nir  # CIMSS synthetic green
    rgb = np.stack([r, g, b], -1)
    return np.clip(cira_stretch(rgb), 0, 1)


def compose(bands: dict[str, np.ndarray], lights: np.ndarray, sza: np.ndarray | None,
            geom: Geometry | None, when: datetime, red_ratio: np.ndarray | None) -> np.ndarray:
    night = night_layer(bands, lights)
    if sza is None or "C02" not in bands:
        return night
    day = day_layer(bands, sza, geom, when, red_ratio)
    w = np.clip((88 - sza) / 8, 0, 1)[..., None]  # blend from solar zenith 80 to 88
    return w * day + (1 - w) * night


# ---------------------------------------------------------------- windows

def _sun_series(lon: np.ndarray, lat: np.ndarray, evening: date):
    lo = np.concatenate([lon[::10, ::10].ravel(), lon[[0, 0, -1, -1], [0, -1, 0, -1]]])
    la = np.concatenate([lat[::10, ::10].ravel(), lat[[0, 0, -1, -1], [0, -1, 0, -1]]])
    t0 = datetime(evening.year, evening.month, evening.day, 16, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=m) for m in range(0, 26 * 60, 5)]
    sz = np.array([solar_zenith(la, lo, t) for t in times])
    return times, sz.min(axis=1), sz.max(axis=1)


def night_window(lon: np.ndarray, lat: np.ndarray, evening: date,
                 sun_below: float) -> tuple[datetime, datetime]:
    """The dark span of the night that starts on `evening` (Eastern date).

    Dark means the sun's zenith angle is at least `sun_below` degrees at every
    point of the box. 90 is sunset; 96 is the end of civil twilight.
    """
    times, szmin, _ = _sun_series(lon, lat, evening)
    dark = szmin >= sun_below
    if not dark.any():
        raise SystemExit(f"no time on the night of {evening} is fully dark over the box")
    i0 = int(np.argmax(dark))
    i1 = i0 + int(np.argmin(dark[i0:])) - 1 if not dark[i0:].all() else len(dark) - 1
    return times[i0], times[i1]


def sunset_reaches_box(lon: np.ndarray, lat: np.ndarray, evening: date) -> datetime:
    """When the sun first sets anywhere in the box (its east edge) on `evening`."""
    times, _, szmax = _sun_series(lon, lat, evening)
    return times[int(np.argmax(szmax >= 90))]


def timed_window(lon: np.ndarray, lat: np.ndarray, evening: date | None, seconds: float,
                 day_seconds: float, fps: float, every: int) -> tuple[datetime, datetime]:
    """A loop of fixed length: `day_seconds` of daylight before sunset first reaches
    the box, then dusk and night for the rest of `seconds`.

    Without `evening`, the latest evening whose loop has finished (with time for
    NOAA's delivery delay) is used.
    """
    n, n_day = round(seconds * fps), round(day_seconds * fps)

    def window(ev: date) -> tuple[datetime, datetime]:
        s = sunset_reaches_box(lon, lat, ev) - timedelta(minutes=every * n_day)
        return s, s + timedelta(minutes=every * (n - 1))

    if evening is not None:
        return window(evening)
    now = datetime.now(timezone.utc)
    today = now.astimezone(EASTERN).date()
    for back in (0, 1, 2):
        s, e = window(today - timedelta(days=back))
        if e <= now - timedelta(minutes=20):
            return s, e
    raise SystemExit("no finished loop window found")


def last_evening(lon: np.ndarray, lat: np.ndarray, sun_below: float) -> date:
    now = datetime.now(timezone.utc)
    today = now.astimezone(EASTERN).date()
    for back in (1, 2):
        _, end = night_window(lon, lat, today - timedelta(days=back), sun_below)
        if end <= now - timedelta(minutes=10):  # allow for NOAA's delivery delay
            return today - timedelta(days=back)
    raise SystemExit("no finished night found")


# ---------------------------------------------------------------- frames

class HiresRed:
    """The 0.5 km red band, averaged down to the output grid, as a ratio to the 2 km band."""

    def __init__(self, keys: dict[str, str], lon: np.ndarray, lat: np.ndarray):
        self.keys, self.lon, self.lat = keys, lon, lat
        self.sampler: Sampler | None = None
        self.lock = threading.Lock()

    def ratio(self, key: str, red_lo: np.ndarray, valid: np.ndarray) -> np.ndarray | None:
        hk = self.keys.get(key.split("_s")[1][:13])
        if hk is None:
            return None
        ds = open_scan(hk)
        with self.lock:
            if self.sampler is None:
                self.sampler = Sampler(ds, self.lon, self.lat)
        s = self.sampler
        a = s.window(ds)["CMI"].values.astype("float32")
        # Average 2 x 2 to 1 km first to keep memory down, then smooth to the output
        # pixel size so the sample is an area average, not one noisy 1 km pixel.
        h2, w2 = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        a = a[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3))
        a = np.nan_to_num(a, nan=0.0)
        sigma = max(0.0, 0.45 * s.step / 2 - 0.3)
        if sigma > 0:
            a = gaussian_filter(a, sigma)
        red_hi = map_coordinates(a, (s.coords - 0.5) / 2, order=1, mode="nearest")
        ok = valid & (red_lo > 0.03) & np.isfinite(red_hi)
        ratio = np.ones_like(red_lo)
        ratio[ok] = np.clip(red_hi[ok] / red_lo[ok], 0.6, 1.6)
        return ratio


def draw_label(im: Image.Image, text: str, corner: str, aspect: float | None) -> None:
    """Burn the time into a corner of the frame.

    With `aspect` (viewport width / height), the corner is that of the centered
    crop a viewport of that shape shows with object-fit: cover, so a phone held
    upright still sees the label.
    """
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=22)
    x0, x1 = 0, im.width
    if aspect is not None and aspect < im.width / im.height:
        visible = im.height * aspect
        x0 = int((im.width - visible) / 2)
        x1 = int(x0 + visible)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right - left, bottom - top
    margin = 18
    x = x0 + margin if corner.endswith("left") else x1 - margin - w
    y = margin if corner.startswith("top") else im.height - margin - h - 4
    draw.text((x - left, y - top), text, fill=(235, 235, 235), font=font)


def render(key: str, lights: np.ndarray, lon: np.ndarray, lat: np.ndarray, sampler: Sampler,
           day: bool, geom: Geometry | None, hires: HiresRed | None,
           label: tuple[str, float | None] = ("bottom-left", None),
           c07_gaps: str = "swap") -> tuple[Image.Image, datetime, dict, list[str]]:
    """One frame. With c07_gaps="untinted", a scan whose 3.9 um band (C07) has gaps
    still renders: C07 only adds the low-cloud tint, so where it is missing the frame
    has no tint and is otherwise whole. The notes say so."""
    when = scan_start(key)
    sza = solar_zenith(lat, lon, when) if day else None
    names = ["C07", "C13"]
    lit = sza is not None and (sza[sampler.valid] < 88).mean() > 0.002
    if lit:
        names += ["C01", "C02", "C03"]
    bands, notes = {}, []
    raw, form = read_bands(key, sampler, names)
    c07_gap = None
    failures = []  # every band that fails, not only the first
    for n, a in raw.items():  # fill values stay NaN for the check
        where = sampler.valid
        if n == "C07" and c07_gaps == "untinted":
            c07_gap = sampler.valid & ~np.isfinite(a)
            where = sampler.valid & np.isfinite(a)  # what is there must still be plausible
            if not where.any():
                continue
        try:
            check_band(n, a, where)
        except BadScan as e:
            failures.append(str(e))
            continue
        bands[n] = np.nan_to_num(a, nan=float(np.nanmedian(a[where])))
    if failures:
        raise BadScan("; ".join(failures), form=form)
    if c07_gap is not None:
        share = float(c07_gap.sum() / sampler.valid.sum())
        if share > MAX_MISSING:
            notes.append(f"C07 missing over {share:.0%} of the box; no low-cloud tint there")
        # C13 in C07's place makes the 10.3 - 3.9 um difference zero: no tint.
        bands["C07"] = np.where(np.isfinite(raw["C07"]), bands.get("C07", raw["C07"]), bands["C13"])
    red_ratio = None
    if lit and hires is not None:
        try:
            red_ratio = hires.ratio(key, bands["C02"], sampler.valid)
        except Exception as e:  # the sharpening is optional; the frame still renders
            print(f"  0.5 km red band skipped for {key.rsplit('/', 1)[-1]}: {e}", flush=True)
    rgb = compose(bands, lights, sza if lit else None, geom, when, red_ratio)
    rgb[~sampler.valid] = 0
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8"))
    if label[0] != "none":
        draw_label(im, when.astimezone(EASTERN).strftime("%b %-d  %-I:%M %p %Z"), *label)
    return im, when, form, notes


def write_outputs(frames_dir: Path, out: Path, formats: set[str], fps: float) -> None:
    if "mp4" in formats:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
             "-i", str(frames_dir / "%04d.png"),
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "24", "-movflags", "+faststart", str(out / "east_night.mp4")],
            check=True,
        )
    if formats & {"webp", "gif"}:
        frames = [Image.open(p) for p in sorted(frames_dir.glob("*.png"))]
        ms = round(1000 / fps)
        if "webp" in formats:
            frames[0].save(out / "east_night.webp", save_all=True, append_images=frames[1:],
                           duration=ms, loop=0, quality=70, method=4)
        if "gif" in formats:
            pal = [f.resize((f.width * 3 // 4, f.height * 3 // 4), Image.LANCZOS)
                   .quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                   for f in frames]
            pal[0].save(out / "east_night.gif", save_all=True, append_images=pal[1:],
                        duration=ms, loop=0, optimize=True)


def _annotate(level: str, title: str, lines: list[str]) -> None:
    """Print lines to the log; on GitHub Actions also as one annotation on the run,
    which keeps all the lines (readable with `gh api .../check-runs/<id>/annotations`)."""
    for line in lines:
        print(f"  {line}", flush=True)
    if os.environ.get("GITHUB_ACTIONS"):
        def esc(t: str, prop: bool = False) -> str:
            t = t.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            return t.replace(":", "%3A").replace(",", "%2C") if prop else t
        print(f"::{level} title={esc(title, True)}::{esc(chr(10).join(lines))}", flush=True)


def report_form(f: dict, out: Path) -> None:
    """Log one run of scans in one form. A known form gets a line only where it
    changed; a new form gets what differs from the closest known form, which of its
    scans rendered or failed and why, and its full detail saved to accept it."""
    if f["known"]:
        if f["previous_form"]:
            print(f"  file form changed at {f['first_scan']} to {f['form']} ({f['era']}), "
                  f"from {f['previous_form']} after {f['previous_scan']}; parts changed: "
                  f"{', '.join(f['changed_from_previous'])}", flush=True)
        return
    n_rej = len(f["rejected"])
    lines = [f"File form {f['form']} is not in forms.json.",
             f"Seen in {f['scans']} scan(s), {f['first_scan']} to {f['last_scan']}: "
             f"{f['rendered']} rendered, {n_rej} rejected."]
    if f["previous_form"]:
        lines.append(f"Previous scan {f['previous_scan']} was in form {f['previous_form']}.")
    if "closest_known" in f:
        c = f["closest_known"]
        lines.append(f"Differences from the closest known form {c['form']} ({c['era']}):")
        lines += [f"  {d}" for d in f["differences"]] or ["  none in the stored detail"]
    else:
        lines.append(f"No stored detail of a known form to compare with ({FORMS_DIR.name}/ is empty).")
    if "differences_from_previous" in f:
        lines.append(f"Differences from the previous scan's form {f['previous_form']}:")
        lines += [f"  {d}" for d in f["differences_from_previous"]]
    for x in f["rejected"]:
        lines.append(f"Rejected {x['scan']}: {x['reason']}")
    path = out / "forms" / f"{f['form']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(f["detail"], indent=1, sort_keys=True))
    lines.append(f"Full detail saved to {path}. If the form is fine, accept it by adding it "
                 f"to forms.json and copying that file to {FORMS_DIR.name}/.")
    level = "error" if n_rej else "warning"
    what = "and some of its scans failed" if n_rej else "all its scans rendered"
    _annotate(level, f"New file form {f['form']}: {what}", lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--night", type=date.fromisoformat,
                    help="Eastern date of the evening the night starts; default: the last full night")
    ap.add_argument("--afternoon", type=float,
                    help="start this many hours before sunset first reaches the box, "
                         "run through the night to first light, with the day layer")
    ap.add_argument("--seconds", type=float,
                    help="fixed loop length in seconds: --day-seconds of daylight before "
                         "sunset reaches the box, then dusk and night")
    ap.add_argument("--day-seconds", type=float, default=2,
                    help="seconds of daylight at the start of a --seconds loop")
    ap.add_argument("--sun-below", type=float, default=90.0,
                    help="solar zenith angle, degrees, that counts as dark (90 sunset, 96 civil dusk)")
    ap.add_argument("--day-night", action="store_true",
                    help="the last --hours ending now, with day and night blended")
    ap.add_argument("--hours", type=float, default=24, help="length of the --day-night loop")
    ap.add_argument("--no-hires", action="store_true", help="skip the 0.5 km red band detail")
    ap.add_argument("--reach", type=int, default=1,
                    help="steps from a frame's time to look for a good scan when the nearest fail")
    ap.add_argument("--c07-gaps", choices=["swap", "untinted"], default="swap",
                    help="a scan with gaps in the 3.9 um band: swap it for a neighbor, or "
                         "render it without the low-cloud tint where the band is missing "
                         "(where there is low cloud, the tint blinks off for that frame)")
    ap.add_argument("--max-dropped", type=float, default=0.1,
                    help="fail without writing videos when more than this share of frames is dropped")
    ap.add_argument("--start", help="UTC override, e.g. 2026-10-29T22:30")
    ap.add_argument("--end", help="UTC override")
    ap.add_argument("--every", type=int, default=10, help="minutes between frames")
    ap.add_argument("--fps", type=float, default=11, help="playback frames per second")
    ap.add_argument("--formats", default="mp4", help="comma list of mp4, webp, gif")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bbox", default=DEFAULT_BBOX, help="lon_min,lat_min,lon_max,lat_max")
    ap.add_argument("--width", type=int, default=1400, help="output width in pixels")
    ap.add_argument("--label", default="bottom-left",
                    choices=["bottom-left", "bottom-right", "top-left", "top-right", "none"],
                    help="corner for the burned-in time, or none")
    ap.add_argument("--label-aspect", default=None,
                    help="keep the time inside the centered crop of a viewport this shape, "
                         "W:H (e.g. 9:20 for a phone held upright)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out / "frames"
    raw_dir = args.out / "frames_raw"

    t0 = time.time()
    grid = Grid(args.bbox, args.width)
    lights = grid.city_lights()
    lon, lat = grid.lonlat()
    print(f"grid {grid.width} x {grid.height}")

    day = args.day_night or args.afternoon is not None or args.seconds is not None
    label_aspect = None
    if args.label_aspect:
        lw, lh = (float(v) for v in args.label_aspect.split(":"))
        label_aspect = lw / lh
    label = (args.label, label_aspect)
    if args.start and args.end:
        start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    elif args.day_night:
        end = datetime.now(timezone.utc) - timedelta(minutes=15)  # NOAA delivery delay
        start = end - timedelta(hours=args.hours)
    elif args.seconds is not None:
        start, end = timed_window(lon, lat, args.night, args.seconds, args.day_seconds,
                                  args.fps, args.every)
    else:
        evening = args.night or last_evening(lon, lat, args.sun_below)
        start, end = night_window(lon, lat, evening, args.sun_below)
        if args.afternoon is not None:
            start = sunset_reaches_box(lon, lat, evening) - timedelta(hours=args.afternoon)
    fmt = "%b %-d %-I:%M %p %Z"
    print(f"window: {start.astimezone(EASTERN):{fmt}} to {end.astimezone(EASTERN):{fmt}}"
          f" ({(end - start).total_seconds() / 3600:.1f} h)")
    slots = list_scans(start, end, args.every, args.reach)
    print(f"{len(slots)} scans, lights in {time.time() - t0:.1f} s")

    # Shared by the workers. The grid comes from the first scan that opens.
    sampler = None
    for key in (k for cands in slots for k in cands):
        try:
            sampler = Sampler(open_scan(key), lon, lat)
            break
        except Exception as e:
            print(f"  grid not read from {key.rsplit('/', 1)[-1]}: {describe_error(e)}", flush=True)
    if sampler is None:
        raise SystemExit("no scan in the window could be opened")
    geom = Geometry(lon, lat, sampler.sat_lon) if day else None
    if day:
        rayleigh()
    hires = None if (not day or args.no_hires) else HiresRed(hires_red_keys(start, end), lon, lat)
    for d in (frames_dir, raw_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()

    # Neighboring slots share candidate scans. A scan rejected for one slot is not
    # read again for the next; the later slot lists it with "repeat".
    rejections: dict[str, dict] = {}
    key_locks: dict[str, threading.Lock] = {}
    locks_lock = threading.Lock()

    def try_scan(key: str):
        with locks_lock:
            lock = key_locks.setdefault(key, threading.Lock())
        with lock:
            if key in rejections:
                return None, {**rejections[key], "repeat": True}
            try:
                return render(key, lights, lon, lat, sampler, day, geom, hires, label,
                              args.c07_gaps), None
            except BadScan as e:
                rej = {"scan": key.rsplit("/", 1)[-1], "reason": str(e), "form": e.form}
                cause = known_cause(scan_start(key), str(e))
                if cause:
                    rej["known_cause"] = cause
                rejections[key] = rej
                return None, rej

    def job(i_cands: tuple[int, list[str]]) -> dict:
        i, cands = i_cands
        rejected = []
        for key in cands:
            out, rej = try_scan(key)
            if rej:
                rejected.append(rej)
                continue
            im, when, form, notes = out
            path = raw_dir / f"{i:04d}.png"
            im.save(path)
            mean = float(np.asarray(im.reduce(8), dtype="float32").mean())
            return {"slot": i, "scan": key.rsplit("/", 1)[-1], "time": when.isoformat(),
                    "path": str(path), "mean": mean, "rejected": rejected, "form": form,
                    **({"notes": notes} if notes else {})}
        return {"slot": i, "scan": None, "rejected": rejected}

    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for n, r in enumerate(pool.map(job, enumerate(slots)), 1):
            results.append(r)
            for rej in (x for x in r["rejected"] if not x.get("repeat")):
                note = f" ({rej['known_cause']})" if rej.get("known_cause") else ""
                print(f"  rejected {rej['scan']}: {rej['reason']}{note}", flush=True)
            for note in r.get("notes", []):
                print(f"  rendered {r['scan']}: {note}", flush=True)
            if n % 10 == 0 or n == len(slots):
                print(f"{n}/{len(slots)} {time.time() - t0:.0f} s", flush=True)

    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    print(f"frames done in {time.time() - t0:.0f} s, peak RSS {peak:.0f} MB")

    # Quality report: swapped scans, dropped slots, brightness jumps. In day-night
    # loops brightness changes fast at sunset, so the jump test is looser there.
    kept = [r for r in results if r["scan"]]
    for j in brightness_outliers([r["mean"] for r in kept], tol=0.4 if day else 0.25):
        kept[j]["outlier"] = True
        print(f"  dropped {kept[j]['scan']}: brightness jump ({kept[j]['mean']:.0f})")
    final = [r for r in kept if not r.get("outlier")]
    dropped = len(slots) - len(final)
    # A slot left empty only by rejections with a known cause does not count toward
    # --max-dropped: the cause is understood and bounded in time.
    known_drops = sum(1 for r in results if not r["scan"] and r["rejected"]
                      and all(x.get("known_cause") for x in r["rejected"]))
    def slim(r: dict) -> dict:
        r = {k: v for k, v in r.items() if k != "form"}
        if r.get("rejected"):
            r["rejected"] = [{k: v for k, v in x.items() if k != "form"} for x in r["rejected"]]
        return r

    forms = form_runs(results)
    for f in forms:
        report_form(f, args.out)
    unread = [x for r in results for x in r["rejected"] if not x.get("form") and not x.get("repeat")]
    if unread:
        print(f"  {len(unread)} scan(s) could not be opened, so their form is unknown:")
        for x in unread:
            print(f"    {x['scan']}: {x['reason']}")
    report = {
        "window_utc": [start.isoformat(), end.isoformat()],
        "slots": len(slots), "frames": len(final), "dropped": dropped,
        "dropped_known_cause": known_drops,
        "swapped": [slim(r) for r in kept if r["rejected"]],
        "unfilled": [slim(r) for r in results if not r["scan"]],
        "outliers": [slim(r) for r in kept if r.get("outlier")],
        "rendered_with_notes": [slim(r) for r in kept if r.get("notes")],
        "scan_forms": [{k: v for k, v in f.items() if k != "detail"} for f in forms],
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"quality: {len(final)}/{len(slots)} frames kept, {len(report['swapped'])} swapped, "
          f"{dropped} dropped ({known_drops} with a known cause)")
    if dropped - known_drops > args.max_dropped * len(slots):
        raise SystemExit(f"too many bad frames ({dropped - known_drops}/{len(slots)} without a "
                         f"known cause); videos not written")
    for n, r in enumerate(final):
        shutil.copy(r["path"], frames_dir / f"{n:04d}.png")

    write_outputs(frames_dir, args.out, set(args.formats.split(",")), args.fps)


if __name__ == "__main__":
    main()
